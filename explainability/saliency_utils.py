import torch
import torch.nn.functional as F
import numpy as np
from captum.attr import IntegratedGradients

def generate_activation_map(model, input_tensor):
    """
    Generates a heatmap based on raw feature map activations from CDFAM-DORN.
    Target: model.head[5] (resnet.layer2)
    """
    
    target_layer = model.head[5]
    activations = {}
    
    def hook_fn(module, inp, out):
        activations['map'] = out.detach()

    handle = target_layer.register_forward_hook(hook_fn)
    
    with torch.no_grad():
        _ = model(input_tensor)
        
    handle.remove()
    
    feature_maps = activations['map']
    
    # 1. Average across channels (Standard CAM aggregation)
    cam = feature_maps.mean(dim=1).squeeze().cpu().numpy()
    
    # 2. CONSISTENT NORMALIZATION (Only Min-Max, remove ReLU-like clipping)
    cam -= cam.min()
    cam /= (cam.max() + 1e-8)
    
    return cam

def calculate_integrated_gradients(model, input_tensor, target_class):
    """
    Calculates Integrated Gradients for a given model and input.
    """
    
    input_tensor = input_tensor.contiguous()
    
    # Define baseline (usually a black image or zero tensor)
    baseline = torch.zeros_like(input_tensor)
    
    # Initialize Integrated Gradients
    ig = IntegratedGradients(model)
    
    # Define baseline (usually a black image or zero tensor)
    baseline = torch.zeros_like(input_tensor) 

    # Compute the attribution
    attributions_tensor, delta = ig.attribute(
        inputs=input_tensor,
        baselines=baseline,
        target=target_class,
        n_steps=50,
        return_convergence_delta=True
    )
    
    # 1. Combine attributions across channels (sum absolute values for visualization)
    attributions_map = attributions_tensor.abs().sum(dim=1).squeeze().detach().cpu().numpy()
    
    # 2. Final Normalization (This is already correct and consistent now)
    attributions_map -= attributions_map.min()
    attributions_map /= (attributions_map.max() + 1e-8)

    return attributions_map