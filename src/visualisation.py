import torch
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import f1_score, roc_auc_score, cohen_kappa_score
import cv2
from src.gradcam import GradCAM

# -----------------------------
# Grad-CAM plotting
# -----------------------------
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

# -----------------------------
# Image perturbations
# -----------------------------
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

# -----------------------------
# Metrics computation
# -----------------------------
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
