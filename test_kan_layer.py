import torch
from models.kan.kan_layer import KANLayer

layer = KANLayer(in_dim=64, out_dim=128, grid_size=5, k=3)
dummy_features = torch.randn(4, 64)
output_features = layer(dummy_features)

print("KAN Layer Output Vector Shape:", output_features.shape)
assert output_features.shape == (4, 128), "KAN edge transformation layer mutated tensor shapes!"
print("Level 4 Verification Passed!")