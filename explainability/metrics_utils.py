import numpy as np
import cv2

def calculate_saliency_iou(map1, map2, threshold=0.8):
    """
    Calculates Intersection over Union (IoU) between two saliency maps 
    after binarizing them using a high threshold.
    
    IoU = Area of Overlap / Area of Union
    
    Args:
        map1 (np.ndarray): Saliency map 1 (e.g., CDFAM map). Assumed to be [0, 1] normalized.
        map2 (np.ndarray): Saliency map 2 (e.g., IG map). Assumed to be [0, 1] normalized.
        threshold (float): Value to binarize the maps (e.g., 0.8 to focus on top 20%).
    """
    
    # Ensure maps are the same size
    if map1.shape != map2.shape:
        # Resize map1 (usually the low-res CDFAM map) to match map2 (high-res IG map)
        h, w = map2.shape
        map1 = cv2.resize(map1, (w, h), interpolation=cv2.INTER_LINEAR)
        
        # CRITICAL FIX: The map is already normalized in saliency_utils.py.
        # DO NOT re-normalize here, as it distorts the thresholding.


    # Binarize the maps: create masks where saliency is above the threshold
    # This identifies the "Region of Importance" (ROI) for each model.
    mask1 = (map1 >= threshold).astype(np.uint8)
    mask2 = (map2 >= threshold).astype(np.uint8)
    
    # Calculate intersection and union
    intersection = np.logical_and(mask1, mask2).sum()
    union = np.logical_or(mask1, mask2).sum()
    
    if union == 0:
        # If neither map has a high saliency area, return 0.0
        return 0.0

    iou = intersection / union
    return iou

def calculate_normalized_jaccard(map1, map2):
    """
    Calculates the Normalized Jaccard Index (NJI) or soft correlation
    using the continuous values of the maps (no binarization).
    
    NJI = (Sum of min(map1, map2)) / (Sum of max(map1, map2))
    """
    
    # Ensure maps are the same size
    if map1.shape != map2.shape:
        h, w = map2.shape
        map1 = cv2.resize(map1, (w, h), interpolation=cv2.INTER_LINEAR)
        
        # CRITICAL FIX: The map is already normalized in saliency_utils.py.
        # DO NOT re-normalize here, as it's not required for soft comparison.

    # Use element-wise min and max
    min_maps = np.minimum(map1, map2)
    max_maps = np.maximum(map1, map2)
    
    numerator = np.sum(min_maps)
    denominator = np.sum(max_maps)
    
    if denominator == 0:
        return 0.0
        
    nji = numerator / denominator
    return nji