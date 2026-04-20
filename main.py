import torch

from data.models.resnet_segmentation import ResNetFeatureExtractor
from data.models.mobilenet_classifier import MobileNetClassifier
from optimization.bear_optimization import BearOptimization

# Initialize models
resnet_model = ResNetFeatureExtractor()
mobilenet_model = MobileNetClassifier(num_classes=3)

# Dummy input (simulate data)
input_data = torch.randn(1, 3, 224, 224)

# Step 1: Feature Extraction (ResNet)
features = resnet_model(input_data)
print("Feature shape:", features.shape)

# Step 2: Classification (MobileNet) ✅ FIXED
output = mobilenet_model(input_data)
print("Prediction:", output)

# Step 3: Optimization (BOA)
boa = BearOptimization()
best_params = boa.optimize(dim=5)

print("Optimized Parameters:", best_params)