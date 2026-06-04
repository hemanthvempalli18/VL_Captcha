"""
models/kan/spline.py
Primitives for evaluating B-spline basis functions given uniform grids of knot intervals.
Highly optimized for GPU autograd using tensor broadcasting.
"""

import torch

def evaluate_b_spline(x: torch.Tensor, grid: torch.Tensor, k: int = 3) -> torch.Tensor:
    """
    Evaluates the B-spline basis functions of degree k via the Cox-de Boor recursion formula.
    
    The underlying mathematics for the Kolmogorov-Arnold representation:
    $$f(\mathbf{x}) = \sum_{q=1}^{2n+1} \Phi_q\left(\sum_{p=1}^{n} \phi_{q,p}(x_p)\right)$$
    
    Args:
        x (torch.Tensor): Input tensor of shape (B, in_dim).
        grid (torch.Tensor): Knot grid of shape (in_dim, G + 2k + 1).
        k (int): Degree of the spline (K=3 for cubic).
        
    Returns:
        torch.Tensor: Evaluated basis functions of shape (B, in_dim, G + k).
    """
    # Expand dimensions for broadcasting: x becomes (B, in_dim, 1)
    x_exp = x.unsqueeze(-1)
    
    # Degree 0 basis (Indicator functions)
    # bases shape: (B, in_dim, G + 2k)
    bases = ((x_exp >= grid[:, :-1]) & (x_exp < grid[:, 1:])).to(x.dtype)
    
    # Cox-de Boor recursive computation for degrees 1 to k
    for degree in range(1, k + 1):
        # Denominators for left and right terms
        left_den = grid[:, degree:-1] - grid[:, :-(degree + 1)]
        right_den = grid[:, degree + 1:] - grid[:, 1:-degree]
        
        # Add epsilon to prevent division by zero in flat knot vectors
        left_den = left_den + (left_den == 0).to(left_den.dtype) * 1e-8
        right_den = right_den + (right_den == 0).to(right_den.dtype) * 1e-8
        
        # Recursive linear interpolation
        left_term = (x_exp - grid[:, :-(degree + 1)]) / left_den
        right_term = (grid[:, degree + 1:] - x_exp) / right_den
        
        bases = left_term * bases[..., :-1] + right_term * bases[..., 1:]
        
    return bases