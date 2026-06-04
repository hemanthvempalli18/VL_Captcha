"""
models/kan/kan_layer.py
A standalone KAN Layer parameterizing each univariate edge activation.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from models.kan.spline import evaluate_b_spline

class KANLayer(nn.Module):
    """
    Computes the univariate edge activations bridging input and output nodes.
    
    Activation formulation:
    $$\phi(x) = w_b \cdot \text{SiLU}(x) + w_s \cdot \sum c_k B_k(x)$$
    """
    def __init__(self, in_dim: int, out_dim: int, grid_size: int = 5, k: int = 3, grid_range: tuple = (-1.0, 1.0)):
        super(KANLayer, self).__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.grid_size = grid_size
        self.k = k
        
        # Number of splines per edge
        self.num_splines = grid_size + k
        
        # Knot grid generation (in_dim, G + 2k + 1)
        h = (grid_range[1] - grid_range[0]) / grid_size
        base_grid = torch.arange(-k, grid_size + k + 1, dtype=torch.float32) * h + grid_range[0]
        self.register_buffer("grid", base_grid.expand(in_dim, -1).clone())
        
        # Trainable parameters
        # Spline coefficients c_k: shape (out_dim, in_dim, G + k)
        self.coef = nn.Parameter(torch.randn(out_dim, in_dim, self.num_splines) * 0.1)
        
        # Scale factors w_b (base) and w_s (spline)
        self.w_base = nn.Parameter(torch.ones(out_dim, in_dim))
        self.w_spline = nn.Parameter(torch.ones(out_dim, in_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input tensor of shape (B, in_dim) or (B, T, in_dim)
            
        Returns:
            Output tensor of shape (B, out_dim) or (B, T, out_dim)
        """
        input_shape = x.shape
        # FIX: Use .reshape() instead of .view() to handle non-contiguous tensors from .permute()
        if x.dim() == 3:
            x = x.reshape(-1, self.in_dim)
            
        B = x.shape[0]
        
        # 1. Evaluate B-spline bases: (B, in_dim, num_splines)
        bases = evaluate_b_spline(x, self.grid, self.k)
        
        # 2. Compute Spline Output using einsum for rapid memory-contiguous dot products
        # b: batch, o: out_dim, i: in_dim, k: spline index
        spline_out = torch.einsum('bik,oik->boi', bases, self.coef)
        
        # 3. Compute Base Output (SiLU)
        base_eval = F.silu(x).unsqueeze(1).expand(B, self.out_dim, self.in_dim)
        
        # 4. Combine and scale
        # \phi(x) = w_b * SiLU(x) + w_s * sum(c_k B_k(x))
        edge_activations = self.w_base.unsqueeze(0) * base_eval + self.w_spline.unsqueeze(0) * spline_out
        
        # 5. Sum across input dimensions (nodes)
        out = edge_activations.sum(dim=-1)
        
        # FIX: Use .reshape() here as well
        if len(input_shape) == 3:
            out = out.reshape(input_shape[0], input_shape[1], self.out_dim)
            
        return out