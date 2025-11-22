import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import f1_score, roc_auc_score, cohen_kappa_score
import cv2
from src.gradcam import GradCAM

# Grad-CAM plotting
def plot_gradcam_batch(dataset, gradcam, indices, preds=None, n_cols=4, device="cpu"):
    """Plot Grad-CAM heatmaps for a batch of images."""
    n_rows = len(indices) // n_cols + (len(indices) % n_cols > 0)
    plt.figure(figsize=(n_cols*4, n_rows*4))
    for i, idx in enumerate(indices):
        img, label = dataset[idx]
        x_tensor = img.unsqueeze(0).to(device)
        heatmap = gradcam.generate_heatmap(x_tensor)

        # Original RGB channels
        orig_img = img[:3].permute(1,2,0).cpu().numpy()
        plt.subplot(n_rows, n_cols, i+1)
        plt.imshow(orig_img.astype(np.uint8))
        plt.imshow(heatmap, cmap="jet", alpha=0.5)
        title = f"GT: {label.item()}"
        if preds is not None:
            title += f", Pred: {preds[idx]}"
        plt.title(title)
        plt.axis("off")
    plt.tight_layout()
    plt.show()

# Image perturbations
def apply_gaussian_blur(img, ksize=5):
    """Apply Gaussian blur to numpy image (H,W,C) uint8."""
    blurred = cv2.GaussianBlur(img, (ksize, ksize), 0)
    return blurred

def adjust_brightness(img, factor=1.2):
    """Multiply pixel intensities by factor."""
    img = np.clip(img.astype(np.float32) * factor, 0, 255)
    return img.astype(np.uint8)

def jpeg_compress(img, quality=50):
    """Apply JPEG compression and decompress."""
    encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), quality]
    is_success, encimg = cv2.imencode('.jpg', img, encode_param)
    if not is_success:
        return img
    decimg = cv2.imdecode(encimg, 1)
    return cv2.cvtColor(decimg, cv2.COLOR_BGR2RGB)

# Metrics computation
def compute_metrics(y_true, y_pred):
    """Compute QWK, macro F1, weighted F1, AUROC (one-hot)"""
    metrics = {}
    metrics["QWK"] = cohen_kappa_score(y_true, y_pred, weights="quadratic")
    metrics["F1_macro"] = f1_score(y_true, y_pred, average="macro")
    metrics["F1_weighted"] = f1_score(y_true, y_pred, average="weighted")
    
    # AUROC requires one-hot labels
    try:
        n_classes = len(np.unique(y_true))
        y_true_bin = np.eye(n_classes)[y_true]
        y_pred_bin = np.eye(n_classes)[y_pred]
        metrics["AUROC"] = roc_auc_score(y_true_bin, y_pred_bin, average="macro")
    except:
        metrics["AUROC"] = None
    
    return metrics

class GradCAMPlusPlus:
    """
    Grad-CAM++ implementation for CNN models.
    Compatible with PyTorch models.
    """

    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None

        # Register hooks
        self.fwd_hook = target_layer.register_forward_hook(self._save_activation)
        self.bwd_hook = target_layer.register_backward_hook(self._save_gradient)

    def _save_activation(self, module, inp, out):
        self.activations = out.detach()

    def _save_gradient(self, module, grad_in, grad_out):
        self.gradients = grad_out[0].detach()

    def __call__(self, input_tensor, class_idx=None):
        """
        input_tensor: shape (1, C, H, W)
        class_idx: optional target class index
        Returns: normalized CAM heatmap [0,1]
        """
        self.model.zero_grad()
        output = self.model(input_tensor)  # shape (1, num_classes)

        if class_idx is None:
            class_idx = output.argmax(dim=1).item()

        # Select the scalar score for the target class
        target_score = output[0, class_idx]
        target_score.backward(retain_graph=True)

        grads = self.gradients   # (1, C, H, W)
        acts = self.activations  # (1, C, H, W)

        # Grad-CAM++ weights
        grads_power_2 = grads ** 2
        grads_power_3 = grads ** 3
        sum_acts = acts.view(acts.size(0), acts.size(1), -1).sum(-1) + 1e-8

        alpha_num = grads_power_2
        alpha_denom = 2 * grads_power_2 + sum_acts[:, :, None, None] * grads_power_3
        alpha = alpha_num / (alpha_denom + 1e-8)
        weights = (grads * F.relu(alpha)).sum(dim=(2, 3))  # fixed: use grads, not target.grad

        # Compute CAM
        cam = F.relu((weights[:, :, None, None] * acts).sum(dim=1))
        cam = cam.unsqueeze(1)  # (N,1,H,W)
        cam = F.interpolate(cam, size=input_tensor.shape[2:], mode="bilinear", align_corners=False)
        cam = cam.squeeze(1)  # (N,H,W)
        cam = cam.squeeze().cpu().numpy()

        # Normalize to 0-1
        cam -= cam.min()
        cam /= (cam.max() + 1e-8)
        return cam
class AttentionRollout:
    def __init__(self, model, attention_layers):
        self.model = model
        self.attention_layers = attention_layers
        self.activations = []
        self.handles = []
        self._register_hooks()

    def _register_hooks(self):
        def hook_fn(module, input, output):
            self.activations.append(output.detach())
        for layer in self.attention_layers:
            handle = layer.register_forward_hook(hook_fn)
            self.handles.append(handle)

    def remove_hooks(self):
        for h in self.handles:
            h.remove()

    def compute_rollout(self, x):
        """
        x: (1, C, H, W)
        Returns: H x W attention map (same spatial size as input)
        """
        self.activations = []
        with torch.no_grad():
            _ = self.model(x)

        rollout_map = torch.ones_like(x[0,0,:,:])  # (H_input, W_input)
        H_input, W_input = rollout_map.shape

        for att in self.activations:
            # att: (1,C,H_att,W_att)
            att_mean = att.mean(dim=1)  # (1,H_att,W_att)
            att_up = F.interpolate(
                att_mean.unsqueeze(1),  # (1,1,H_att,W_att)
                size=(H_input,W_input),
                mode='bilinear',
                align_corners=False
            ).squeeze(1)  # (1,H_input,W_input)
            att_up = att_up / (att_up.sum() + 1e-8)
            rollout_map = rollout_map * att_up.squeeze(0)

        # Normalize to [0,1] for visualization
        rollout_map = (rollout_map - rollout_map.min()) / (rollout_map.max() - rollout_map.min() + 1e-8)
        return rollout_map.cpu().numpy()

def channel_importance_map(model, input_tensor, target_class=None, device='cpu'):
    """
    Computes channel importance for a single input tensor.
    
    Args:
        model: trained PyTorch model
        input_tensor: torch.Tensor of shape (C, H, W)
        target_class: int, optional, if None use predicted class
        device: str, 'cpu' or 'cuda'
        
    Returns:
        importance: numpy array of shape (C,) with importance per channel
    """
    model.eval()
    x = input_tensor.unsqueeze(0).to(device)  # (1, C, H, W)
    x.requires_grad = True

    # Forward pass
    logits = model(x)
    if target_class is None:
        target_class = logits.argmax(dim=1).item()

    # Zero gradients
    model.zero_grad()

    # Backward pass
    loss = logits[0, target_class]
    loss.backward()

    # Gradients w.r.t input channels
    grads = x.grad[0]  # (C, H, W)

    # Aggregate gradients per channel (mean absolute value)
    importance = grads.abs().mean(dim=(1, 2)).cpu().numpy()

    # Normalize to sum=1
    importance /= importance.sum() + 1e-8

    return importance

def plot_channel_importance(importance, channel_names=None):
    """
    Simple bar plot for channel importance.
    """
    C = len(importance)
    if channel_names is None:
        channel_names = [f'Ch {i}' for i in range(C)]
    plt.figure(figsize=(6,4))
    plt.bar(channel_names, importance)
    plt.ylabel("Normalized Importance")
    plt.title("Channel Importance")
    plt.show()