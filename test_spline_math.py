import torch
from models.kan.spline import evaluate_b_spline

# Standard parameter settings: 5 knot intervals (G=5), order-3 cubic splines (k=3)
G = 5
k = 3
grid_range = (-1.0, 1.0)
h = (grid_range[1] - grid_range[0]) / G

# Generate knot grid required by the evaluator: shape (in_dim, G + 2k + 1) -> (1, 12)
base_grid = torch.arange(-k, G + k + 1, dtype=torch.float32) * h + grid_range[0]
grid = base_grid.unsqueeze(0) 

# Dummy activations: 10 samples, 1 feature dimension -> (10, 1)
dummy_activations = torch.linspace(-1.0, 1.0, 10).unsqueeze(1)

basis_weights = evaluate_b_spline(dummy_activations, grid, k)
print("Evaluated Spline Basis Shape:", basis_weights.shape)

# Given Grid=5 and Order=3, total individual basis components must equal G + K = 8
# Output shape: (Batch, in_dim, num_bases) -> (10, 1, 8)
assert basis_weights.shape == (10, 1, 8), f"Spline basis dimension mismatch! Found: {basis_weights.shape}"
print("Level 3 Verification Passed!")