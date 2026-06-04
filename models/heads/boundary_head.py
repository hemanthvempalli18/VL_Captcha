"""
models/heads/boundary_head.py
The Character Boundary Prediction Head (CBPH).
A 1D convolutional tracker processing the sequence features to calculate the 
probability of a character change at time-step t.
"""

import torch
import torch.nn as nn

class BoundaryHead(nn.Module):
    """
    Processes the sequence features to predict character transitions.
    Output represents the probability of a character boundary at each time step.
    """
    def __init__(self, d_model: int = 256):
        super().__init__()
        # 1D Convolution over the temporal dimension
        # Input: (B, C, T) -> Output: (B, 1, T)
        self.conv = nn.Conv1d(
            in_channels=d_model, 
            out_channels=1, 
            kernel_size=3, 
            padding=1
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x (torch.Tensor): Sequence features from A-KAN blocks. Shape: (B, T, d_model)
            
        Returns:
            torch.Tensor: Boundary probabilities. Shape: (B, T, 1)
        """
        # Transpose to (B, C, T) to satisfy PyTorch 1D Conv requirements
        x_t = x.transpose(1, 2)
        
        # Apply localized temporal convolution
        out_t = self.conv(x_t)
        
        # Transpose back to sequence format (B, T, 1)
        out = out_t.transpose(1, 2)
        
        # Apply Sigmoid to yield soft boundary probabilities
        return torch.sigmoid(out)