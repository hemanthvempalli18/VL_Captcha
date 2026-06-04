import torch
from models.heads.boundary_head import BoundaryHead

# Initialize with d_model=256 to match the A-KAN output
head = BoundaryHead(d_model=256)
dummy_sequence = torch.randn(2, 40, 256)
boundary_logits = head(dummy_sequence)

print("Boundary Tracker Tensor Output Shape:", boundary_logits.shape)
assert boundary_logits.shape == (2, 40, 1), "Boundary tracker tracking map violation!"
print("Level 1 Verification Passed!")