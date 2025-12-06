import torch
import torch.nn as nn
import torchvision.models as models

class ExplainerResNet(nn.Module):
    """
    Standard ResNet-18 Classifier with 5-channel input.
    Adapted for Cross-Entropy loss and Saliency Distillation/IG compatibility.
    """
    def __init__(self, num_classes=5, in_channels=5):
        super().__init__()
        
        # Load Pre-trained ResNet-18
        resnet = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        
        # 1. Adapt conv1 for 5 input channels
        original_conv1 = resnet.conv1
        self.conv1 = nn.Conv2d(in_channels, original_conv1.out_channels, 
                              kernel_size=original_conv1.kernel_size, 
                              stride=original_conv1.stride, 
                              padding=original_conv1.padding, 
                              bias=original_conv1.bias)
        
        # Initialize new_conv1 weights by averaging original RGB weights
        with torch.no_grad():
            mean_weights = original_conv1.weight.data.mean(dim=1, keepdim=True)
            self.conv1.weight.data = mean_weights.repeat(1, in_channels, 1, 1)

        # 2. Define the Head (Initial layers up to layer2, which produces the 128x28x28 features)
        self.head = nn.Sequential(
            self.conv1,
            resnet.bn1,
            resnet.relu,
            resnet.maxpool,
            resnet.layer1,
            resnet.layer2, # <-- Feature map layer for distillation/saliency
        )
        
        # 3. Define the Tail (Layers layer3 onwards to classification head)
        # This is the module we will explicitly call in the distillation loop
        self.tail = nn.Sequential(
            resnet.layer3,
            resnet.layer4,
            resnet.avgpool,
            nn.Flatten(1),
            nn.Linear(resnet.fc.in_features, num_classes) # Final classification layer
        )

        # Assign the final classification layer for easy access in the forward pass
        self.fc = self.tail[-1] 
        
    def forward(self, x, return_features=False):
        
        features = self.head(x)
        
        if return_features:
            return features 
            
        # Explicitly define logits to guarantee a single tensor is returned
        logits = self.tail(features)
        
        return logits # Ensure only this single tensor is returned
