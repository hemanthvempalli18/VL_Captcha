import torch
from models.backbone.resnet import ResNet18OCR

backbone = ResNet18OCR()
dummy_input = torch.randn(2, 3, 48, 320)
feature_map = backbone(dummy_input)

print("Backbone Output Feature Tensor Shape:", feature_map.shape)

# The contract demands the spatial dimensions are flattened to sequence length T=40 and Channels=512
assert feature_map.shape == (2, 40, 512), f"Backbone sequential shape contract failed! Found: {feature_map.shape}"
print("Level 5 Verification Passed!")