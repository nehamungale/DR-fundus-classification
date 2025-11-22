import torch
import torch.nn as nn
import torch.nn.functional as F

class ChannelAttention(nn.Module):
    def __init__(self, in_channels, reduction=8):
        super().__init__()
        self.fc1 = nn.Linear(in_channels, in_channels // reduction)
        self.fc2 = nn.Linear(in_channels // reduction, in_channels)

    def forward(self, x):
        b, c, h, w = x.shape
        avg = x.mean(dim=[2, 3])      # B×C
        att = self.fc1(avg)
        att = F.relu(att)
        att = self.fc2(att)
        att = torch.sigmoid(att).view(b, c, 1, 1)
        return x * att


class CDFAMModel(nn.Module):
    def __init__(self, num_classes=5, in_channels=5):
        super().__init__()

        # Feature extractor
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channels, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        self.conv2 = nn.Sequential(
            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        # CDFAM: channel attention
        self.att = ChannelAttention(64)

        self.conv3 = nn.Sequential(
            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1,1))
        )

        self.fc = nn.Linear(128, num_classes)

    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)

        x = self.att(x)

        x = self.conv3(x)
        x = x.view(x.size(0), -1)
        return self.fc(x)
