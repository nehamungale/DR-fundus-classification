import torch
import torch.nn.functional as F
class GradCAM:
    """
    Simple Grad-CAM implementation for ResNet-style models.
    """

    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer

        self.gradients = None
        self.activations = None

        # Hook for forward pass
        self.fwd_hook = target_layer.register_forward_hook(self._save_activation)

        # Hook for backward pass
        self.bwd_hook = target_layer.register_backward_hook(self._save_gradient)

    # ---------------------------------------------------------

    def _save_activation(self, module, inp, out):
        self.activations = out.detach()

    def _save_gradient(self, module, grad_in, grad_out):
        self.gradients = grad_out[0].detach()

    # ---------------------------------------------------------

    def generate_heatmap(self, input_tensor, class_index=None):
        """
        input_tensor: (1, C, H, W)
        class_index: optional target class
        """
        self.model.zero_grad()

        output = self.model(input_tensor)         # forward

        if class_index is None:
            class_index = output.argmax(dim=1).item()

        target = output[:, class_index]
        target.backward()                         # backprop

        # Compute Grad-CAM
        grads = self.gradients                    # (1, 512, h, w)
        acts = self.activations                   # (1, 512, h, w)

        weights = grads.mean(dim=(2, 3), keepdim=True)  # (1, 512, 1, 1)

        cam = (weights * acts).sum(dim=1)         # (1, h, w)
        cam = F.relu(cam)

        cam = cam.squeeze().cpu().numpy()

        # Normalize to [0,1]
        cam -= cam.min()
        cam /= (cam.max() + 1e-8)

        return cam
