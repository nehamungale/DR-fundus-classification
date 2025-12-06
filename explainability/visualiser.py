import matplotlib.pyplot as plt
import numpy as np
import cv2

def plot_cross_model_explanation(original_img_np, cdfam_map, ig_map, true_label, pred_label):   
    """
    Plots the three key maps for cross-model explanation.
    """
    fig, axes = plt.subplots(1, 3, figsize=(15, 6))
    
    # Rescale and normalize the original image for display (assuming it's a 3-channel slice)
    display_img = original_img_np[0:3, :, :].transpose(1, 2, 0) # C, H, W -> H, W, C
    display_img = (display_img - display_img.min()) / (display_img.max() - display_img.min() + 1e-8)

    # Get the target dimensions (224, 224) from the IG map
    target_h, target_w = ig_map.shape
    
    # Use OpenCV's resize function for image interpolation
    cdfam_map_upsampled = cv2.resize(
        cdfam_map, 
        (target_w, target_h), 
        interpolation=cv2.INTER_LINEAR # Smooth resizing
    )
    
    # Re-normalize the upsampled map to [0, 1]
    cdfam_map_upsampled -= cdfam_map_upsampled.min()
    cdfam_map_upsampled /= (cdfam_map_upsampled.max() + 1e-8)
    
    # --- Plot 1: CDFAM Model (Raw Activation Map) ---
    axes[0].imshow(display_img)
    axes[0].imshow(cdfam_map_upsampled, cmap='jet', alpha=0.5) # Plot the upsampled version
    axes[0].set_title(f"1. CDFAM (Complex) Activation Map (Resized)", fontsize=10)
    axes[0].axis('off')

    # --- Plot 2: Explainer Model (Integrated Gradients) ---
    axes[1].imshow(display_img)
    axes[1].imshow(ig_map, cmap='hot', alpha=0.6)
    axes[1].set_title(f"2. Explainer (Simple) Integrated Gradients (Why: {ig_map.shape})", fontsize=10)
    axes[1].axis('off')
    
    # --- Plot 3: Refined Intersection Map ---
    # Intersection = Activation * Attribution (Highlights regions both models agree are important)
    refined_map = np.clip(cdfam_map_upsampled * ig_map, 0, 1) # Element-wise multiplication  
      
    axes[2].imshow(display_img)
    axes[2].imshow(refined_map, cmap='viridis', alpha=0.6)
    axes[2].set_title("3. Refined Cross-Model Evidence (Intersection)", fontsize=10)
    axes[2].axis('off')

    # --- Super Title ---
    plt.suptitle(f"Cross-Model Explainability | True Label: {true_label} | Predicted Label: {pred_label}", fontsize=14, y=1.02)
    plt.tight_layout()
    plt.show()

# You can trigger an image of a complex visualization comparison here if you like
