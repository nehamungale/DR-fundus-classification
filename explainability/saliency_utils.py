import torch
import torch.nn.functional as F
import numpy as np
from captum.attr import IntegratedGradients

def generate_activation_map(model, input_tensor):
    """
    Generates a heatmap based on raw feature map activations from CDFAM-DORN.
    Target: model.head[5] (resnet.layer2)
    """
    #model.eval()
    
    # Assuming model.head[5] is still the resnet.layer2 module.
    target_layer = model.head[5]
    
    activations = {}
    
    def hook_fn(module, inp, out):
        activations['map'] = out.detach()

    handle = target_layer.register_forward_hook(hook_fn)
    
    with torch.no_grad():
        _ = model(input_tensor)
        
    handle.remove()
    
    feature_maps = activations['map']
    
    # 1. Average across channels
    cam = feature_maps.mean(dim=1).squeeze().cpu().numpy()
    
    # 2. Normalize and positive-clip (ReLU-like)
    cam = np.maximum(cam, 0)
    cam -= cam.min()
    cam /= (cam.max() + 1e-8)
    
    return cam

def calculate_integrated_gradients(model, input_tensor, target_class):
    """
    Calculates Integrated Gradients for a given model and input.
    """
    
    input_tensor = input_tensor.contiguous()
    
    # CRITICAL FIX: REMOVE this line, as 'model' may be a function wrapper
    # model.eval() 
    
    # Define baseline (usually a black image or zero tensor)
    baseline = torch.zeros_like(input_tensor)
    
    # Initialize Integrated Gradients
    ig = IntegratedGradients(model)
    
    # Define baseline (usually a black image or zero tensor)
    baseline = torch.zeros_like(input_tensor) 

    # Compute the attribution
    # If the wrapper handles the target, target should be None here.
    attributions_tensor, delta = ig.attribute(
        inputs=input_tensor,
        baselines=baseline,
        target=target_class, # This will be None if the wrapper is used
        n_steps=50,
        return_convergence_delta=True
    )
    
    # Check completeness property (optional, but good for reporting)
    # print(f"IG Convergence Delta: {delta.mean().item():.6f}")

    # 1. Combine attributions across channels (sum absolute values for visualization)
    # Result is B x H x W
    attributions_map = attributions_tensor.abs().sum(dim=1).squeeze().detach().cpu().numpy()
    
    # 2. Final Normalization
    attributions_map -= attributions_map.min()
    attributions_map /= (attributions_map.max() + 1e-8)

    return attributions_map