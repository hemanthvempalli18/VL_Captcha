import torch
from models.kan.ms_kan_fp import MultiScaleKANPyramid

pyramid = MultiScaleKANPyramid(in_dims=[64, 128, 256], out_dim=256, target_seq_len=40)

# Simulate structural feature map streams coming out of the ResNet trunk 
# after the height dimension has been squeezed and permuted to (B, Time, Channels)
stride_4 = torch.randn(2, 80, 64)
stride_8 = torch.randn(2, 40, 128)
stride_16 = torch.randn(2, 20, 256)

# The MS-KAN-FP expects a list of features
fused_timeline = pyramid([stride_4, stride_8, stride_16])

print("Pyramid Consolidated Tensor Shape [Batch, Time, Features]:", fused_timeline.shape)
assert fused_timeline.shape == (2, 40, 256), "Feature pyramid multi-scale fusion dimensional mismatch!"
print("Level 2 Verification Passed!")