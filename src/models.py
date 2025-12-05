import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models

class ChannelAttention(nn.Module):
    """
    CDFAM Channel Attention Mechanism.
    """
    def __init__(self, in_channels, reduction=8):
        super().__init__()
        # Reduction factor for the linear layers
        self.fc1 = nn.Linear(in_channels, in_channels // reduction)
        self.fc2 = nn.Linear(in_channels // reduction, in_channels)

    def forward(self, x):
        b, c, h, w = x.shape
        avg = x.mean(dim=[2, 3])      # Global average pooling (B x C)
        
        # Squeeze-and-Excitation path
        att = self.fc1(avg)
        att = F.relu(att)
        att = self.fc2(att)
        att = torch.sigmoid(att).view(b, c, 1, 1) # Reshape to B x C x 1 x 1
        
        return x * att # Scale features

# --- The CDFAMModel with Frozen ResNet Feature Enhancement ---
class CDFAMModel(nn.Module):
    def __init__(self, num_classes=5, in_channels=5):
        super().__init__()
        
        # 1. Load Pre-trained ResNet-18 and initialize weights
        resnet = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        
        # 2. Adapt the first layer for 5 input channels (RGB + CLAHE + Laplacian)
        original_conv1 = resnet.conv1
        new_conv1 = nn.Conv2d(in_channels, original_conv1.out_channels, 
                              kernel_size=original_conv1.kernel_size, stride=original_conv1.stride, 
                              padding=original_conv1.padding, bias=original_conv1.bias)
        
        # Initialize new_conv1 weights by averaging the 3 original RGB channels
        with torch.no_grad():
            mean_weights = original_conv1.weight.data.mean(dim=1, keepdim=True)
            new_conv1.weight.data = mean_weights.repeat(1, in_channels, 1, 1)

        # 3. Define the Frozen Feature Extractor (ResNet up to layer 2)
        self.features_frozen = nn.Sequential(
            new_conv1,
            resnet.bn1,
            resnet.relu,
            resnet.maxpool,
            resnet.layer1, # Output 64 channels
            resnet.layer2, # Output 128 channels
        )

        # 4. Freeze all parameters in the feature extractor
        for param in self.features_frozen.parameters():
            param.requires_grad = False
            
        # 5. Custom Trainable Blocks (CDFAM logic starts here)
        # Input channel count is 128 (from ResNet layer2)
        self.att = ChannelAttention(128) # Trainable CDFAM Attention

        # Custom Conv 3: ResNet layers 3 and 4 (Trainable)
        self.conv3 = nn.Sequential(
            resnet.layer3, # Output 256 channels
            resnet.layer4, # Output 512 channels
            nn.AdaptiveAvgPool2d((1,1))
        )
        
        # Final fully connected layer (DORN Output: K-1 = 4)
        self.fc = nn.Linear(512, num_classes - 1) 

    def forward(self, x):
        # 1. Frozen Feature Extraction
        x = self.features_frozen(x)
        
        # 2. Custom Attention and Classification
        x = self.att(x)
        x = self.conv3(x)
        x = x.view(x.size(0), -1)
        
        # 3. DORN Output (Sigmoid for cumulative probabilities)
        return torch.sigmoid(self.fc(x))


# --- Original Class (Retained for backwards compatibility if needed, but not used now) ---
class WeightedDRClassifier(nn.Module):
    def __init__(self, num_classes=5):
        super(WeightedDRClassifier, self).__init__()
        
        # Simplified standard CNN blocks...
        self.conv1 = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1),
            nn.ReLU()
        )
        
        self.conv2 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.Conv2d(128, 128, kernel_size=3, stride=1, padding=1),
            nn.ReLU()
        )
        
        self.conv3 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=1),
            nn.ReLU()
        )
        
        self.att = nn.Sequential(
            nn.Linear(256*28*28, 512),
            nn.ReLU(),
            nn.Linear(512, 256)
        )
        
        self.fc = nn.Linear(256, num_classes)
        
    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        b, c, h, w = x.size()
        x_flat = x.view(b, -1)
        att_out = self.att(x_flat)
        logits = self.fc(att_out)
        return logits