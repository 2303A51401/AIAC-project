# models/mobilenet_classifier.py
import torch
import torch.nn as nn
from torchvision.models import mobilenet_v2, MobileNet_V2_Weights

class MobileNetClassifier(nn.Module):
    def __init__(self, num_classes=3):
        super(MobileNetClassifier, self).__init__()
        
        # Updated (no warning)
        mobilenet = mobilenet_v2(weights=MobileNet_V2_Weights.DEFAULT)
        
        self.features = mobilenet.features
        self.pool = nn.AdaptiveAvgPool2d((1,1))
        self.fc = nn.Linear(1280, num_classes)

    def forward(self, x):
        x = self.features(x)
        x = self.pool(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return x