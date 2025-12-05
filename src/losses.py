import torch
import torch.nn as nn
from torch.nn.modules.loss import _WeightedLoss

# --- DEFINITIVE FINAL FILE: src/losses.py ---

class DORNLoss(_WeightedLoss):
    """
    Deep Ordinal Regression Network (DORN) Loss with class and boundary weighting.
    - 'weight' handles class imbalance (inverse frequency).
    - 'threshold_weights' handles boundary importance (e.g., boosting k=2, k=3).
    """
    # CRITICAL FIX: Ensure both required arguments are defined here.
    def __init__(self, weight=None, threshold_weights=None, reduction='mean'): 
        
        # 'weight' (class weights) is passed to the parent's constructor
        super(DORNLoss, self).__init__(weight=weight, reduction=reduction)
        self.bce = nn.BCELoss(reduction='none') 
        self.threshold_weights = threshold_weights
        
    def forward(self, input, target):
        K = input.size(1) + 1 
        N = input.size(0)    

        # 1. Create the Ordinal Target Vector Y_ord
        Y_ord = torch.zeros(N, K - 1, device=input.device)
        for i in range(N):
            Y_ord[i, int(target[i]):] = 1 

        # 2. Calculate the Cumulative BCE Loss
        bce_output = self.bce(input, Y_ord) 

        # 3. Apply Sample-wise Class Weighting (for imbalance)
        if self.weight is not None:
            sample_weights = self.weight[target].unsqueeze(1).expand_as(bce_output)
            bce_output = bce_output * sample_weights
        
        # 4. Apply Boundary-Aware Threshold Weighting (The new feature)
        if self.threshold_weights is not None:
            bce_output = bce_output * self.threshold_weights.unsqueeze(0).expand_as(bce_output)
        
        # 5. Reduction
        loss = bce_output.sum(dim=1)
        
        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        else:
            return loss
            
# dorn_to_class remains unchanged
def dorn_to_class(dorn_output):
    """Converts DORN cumulative probabilities (P(<=k)) into final class prediction (0-4)."""
    N, K_minus_1 = dorn_output.size()
    predicted_classes = torch.full((N,), K_minus_1, device=dorn_output.device) 
    
    for k in range(K_minus_1): 
        mask = (dorn_output[:, k] > 0.5)
        update_mask = (predicted_classes == K_minus_1) & mask
        predicted_classes[update_mask] = k
        
    return predicted_classes.long()