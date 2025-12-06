import numpy as np
import cv2

def calculate_saliency_iou(map1, map2, threshold=0.8):
    """
    Calculates Intersection over Union (IoU) between two saliency maps 
    after binarizing them using a high threshold.
    
    IoU = Area of Overlap / Area of Union
    """
    
    # Ensure maps are the same size (CRITICAL: assuming map1 is the smaller one 
    # if it came from the CDFAM model's raw features)
    if map1.shape != map2.shape:
        # Resize map1 (usually the low-res CDFAM map) to match map2 (high-res IG map)
        h, w = map2.shape
        map1 = cv2.resize(map1, (w, h), interpolation=cv2.INTER_LINEAR)
        # Re-normalize after resizing
        map1 = np.maximum(map1, 0)
        map1 = map1 / (map1.max() + 1e-8)


    # Binarize the maps: create masks where saliency is above the threshold
    # This identifies the "Region of Importance" (ROI) for each model.
    mask1 = (map1 >= threshold).astype(np.uint8)
    mask2 = (map2 >= threshold).astype(np.uint8)
    
    # Calculate intersection and union
    intersection = np.logical_and(mask1, mask2).sum()
    union = np.logical_or(mask1, mask2).sum()
    
    if union == 0:
        # If neither map has a high saliency area, return 0 or 1, depending on context.
        # Returning 0 indicates no strong agreement found.
        return 0.0

    iou = intersection / union
    return iou

def calculate_normalized_jaccard(map1, map2):
    """
    Calculates the Normalized Jaccard Index (or soft correlation)
    using the continuous values of the maps (no binarization).
    
    This measures the continuous agreement of high activation regions.
    NJI = (Sum of min(map1, map2)) / (Sum of max(map1, map2))
    """
    
    # Ensure maps are the same size
    if map1.shape != map2.shape:
        h, w = map2.shape
        map1 = cv2.resize(map1, (w, h), interpolation=cv2.INTER_LINEAR)
        map1 = np.maximum(map1, 0)
        map1 = map1 / (map1.max() + 1e-8)

    # Use element-wise min and max
    min_maps = np.minimum(map1, map2)
    max_maps = np.maximum(map1, map2)
    
    numerator = np.sum(min_maps)
    denominator = np.sum(max_maps)
    
    if denominator == 0:
        return 0.0
        
    nji = numerator / denominator
    return nji