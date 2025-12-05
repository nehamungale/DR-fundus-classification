# --- NEW/MODIFIED FILE: src/metrics.py ---

import numpy as np
from sklearn.metrics import cohen_kappa_score

def quadratic_weighted_kappa(y_true, y_pred):
    """
    Calculates the Quadratic Weighted Kappa (QWK) score.
    This is the definitive metric for the Diabetic Retinopathy grading task.
    
    Args:
        y_true (list or np.array): True integer labels (0-4).
        y_pred (list or np.array): Predicted integer labels (0-4).
        
    Returns:
        float: The QWK score.
    """
    # Ensure inputs are numpy arrays
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    
    # Calculate the score using sklearn's implementation with the 'quadratic' weight
    # The labels must be known (0 to 4) for the confusion matrix calculation.
    score = cohen_kappa_score(y_true, y_pred, labels=[0, 1, 2, 3, 4], weights='quadratic')
    
    return score

# You can add other metrics like F1, precision, recall here as well.