"""
models/kan/kan_block.py
A stacked Multi-Layer KAN component featuring adaptive grid tracking.
"""

import torch
import torch.nn as nn
from typing import List
from models.kan.kan_layer import KANLayer

class KANBlock(nn.Module):
    """
    Stacked KAN layers with automatic Exponential Moving Average (EMA) 
    grid tracking to adjust spline boundaries based on activation distributions.
    """
    def __init__(self, layer_dims: List[int], grid_size: int = 5, k: int = 3, grid_momentum: float = 0.99):
        super(KANBlock, self).__init__()
        self.layers = nn.ModuleList()
        self.grid_momentum = grid_momentum
        self.k = k
        self.grid_size = grid_size
        
        for i in range(len(layer_dims) - 1):
            self.layers.append(
                KANLayer(
                    in_dim=layer_dims[i],
                    out_dim=layer_dims[i+1],
                    grid_size=grid_size,
                    k=k
                )
            )
            
        # Buffers for activation tracking
        self.register_buffer("update_grids", torch.tensor(True))

    def _update_grid_bounds(self, layer: KANLayer, x: torch.Tensor):
        """
        Dynamically shifts the knot grid to cover the empirical domain of the activations.
        """
        # FIX: Use .reshape() instead of .view() to handle non-contiguous tensors
        if x.dim() == 3:
            x = x.reshape(-1, x.shape[-1])
            
        with torch.no_grad():
            batch_min = x.min(dim=0)[0]
            batch_max = x.max(dim=0)[0]
            
            # Add margin
            margin = (batch_max - batch_min) * 0.05
            target_min = batch_min - margin
            target_max = batch_max + margin
            
            # Current boundaries from the grid tensor
            current_min = layer.grid[:, self.k]
            current_max = layer.grid[:, -(self.k + 1)]
            
            # EMA Update
            new_min = self.grid_momentum * current_min + (1 - self.grid_momentum) * target_min
            new_max = self.grid_momentum * current_max + (1 - self.grid_momentum) * target_max
            
            # Recompute uniform knots per input dimension
            h = (new_max - new_min) / self.grid_size
            
            # Shape: (in_dim, G + 2k + 1)
            steps = torch.arange(-self.k, self.grid_size + self.k + 1, device=x.device, dtype=x.dtype).unsqueeze(0)
            new_grid = new_min.unsqueeze(1) + steps * h.unsqueeze(1)
            
            layer.grid.copy_(new_grid)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input sequence tensor of shape (B, T, in_dim)
        """
        for layer in self.layers:
            if self.training and self.update_grids:
                self._update_grid_bounds(layer, x)
            x = layer(x)
        return x