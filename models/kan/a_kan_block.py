"""
models/kan/a_kan_block.py
Attention-Augmented KAN Block (A-KAN).
Replaces standard MLPs inside a Transformer architecture with stacked KAN layers.
"""

import torch
import torch.nn as nn
from models.kan.kan_block import KANBlock

class AKANBlock(nn.Module):
    """
    A Transformer-style sequence block replacing the standard MLP FFN with a 
    Multi-Layer KAN (Kolmogorov-Arnold Network).
    
    Equation:
    u_t = LN(h_t + MHSA(h_t))
    h'_t = LN(u_t + KAN(u_t))
    """
    def __init__(self, d_model: int = 256, n_heads: int = 4, dropout: float = 0.1):
        super(AKANBlock, self).__init__()
        
        # Multi-Head Self Attention
        self.mhsa = nn.MultiheadAttention(embed_dim=d_model, num_heads=n_heads, 
                                          dropout=dropout, batch_first=True)
        
        # Layer Normalizations
        self.ln1 = nn.LayerNorm(d_model)
        self.ln2 = nn.LayerNorm(d_model)
        
        # Position-wise Feed-Forward Network modeled entirely via KAN
        # CORRECTED: 1-to-1 mapping [d_model, d_model] avoids quadratic parameter explosion
        self.kan_ffn = KANBlock(layer_dims=[d_model, d_model], grid_size=5, k=3)
        
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x (torch.Tensor): Sequence tensor of shape (B, T, d_model).
        Returns:
            torch.Tensor: Transformed sequence of shape (B, T, d_model).
        """
        B, T, C = x.shape
        
        # 1. Multi-Head Self Attention & Residual
        attn_out, _ = self.mhsa(x, x, x)
        u = self.ln1(x + self.dropout(attn_out))
        
        # 2. KAN Feed-Forward & Residual
        kan_out = self.kan_ffn(u)
        out = self.ln2(u + self.dropout(kan_out))
        
        assert out.shape == (B, T, C), \
            f"A-KAN Output Contract Violation: Expected {(B, T, C)}, got {out.shape}"
            
        return out