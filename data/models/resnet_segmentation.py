# models/resnet_segmentation.py
import torch
import torch.nn as nn
from torchvision.models import resnet18, ResNet18_Weights

class ResNetFeatureExtractor(nn.Module):
    def __init__(self):
        super(ResNetFeatureExtractor, self).__init__()
        
        # Updated (no warning)
        resnet = resnet18(weights=ResNet18_Weights.DEFAULT)
        
        # Remove fully connected layer
        self.features = nn.Sequential(*list(resnet.children())[:-2])

    def forward(self, x):
        x = self.features(x)
        return x  # Feature maps