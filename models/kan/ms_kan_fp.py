"""
models/kan/ms_kan_fp.py
Multi-Scale KAN Feature Pyramid (MS-KAN-FP).
Extracts multi-scale features, projects them via KAN layers, temporally 
aligns them, and fuses them using a learned softmax attention weighting.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List

from models.kan.kan_layer import KANLayer

class MultiScaleKANPyramid(nn.Module):
    """
    Fuses hierarchical features from the CNN backbone into a unified 1D sequence.
    Input Contract: List of 3 tensors of shape (B, T_s, C_s)
    Output Contract: Tensor of shape (B, T_target, out_dim)
    """
    def __init__(self, in_dims: List[int] = [64, 128, 256], out_dim: int = 256, target_seq_len: int = 40):
        super(MultiScaleKANPyramid, self).__init__()
        self.out_dim = out_dim
        self.target_seq_len = target_seq_len
        
        # Spatial KAN projections for each scale
        self.kan_projections = nn.ModuleList([
            KANLayer(in_dim=dim, out_dim=out_dim, grid_size=5, k=3) 
            for dim in in_dims
        ])
        
        # Learnable fusion attention weights (beta parameters)
        self.fusion_weights = nn.Parameter(torch.ones(len(in_dims)))

    def forward(self, features: List[torch.Tensor]) -> torch.Tensor:
        """
        Args:
            features (List[torch.Tensor]): List of sequence tensors from backbone.
                                           Expected shapes: (B, 80, 64), (B, 40, 128), (B, 20, 256)
        Returns:
            torch.Tensor: Fused sequence of shape (B, 40, 256)
        """
        assert len(features) == len(self.kan_projections), \
            f"Expected {len(self.kan_projections)} feature maps, got {len(features)}"
            
        aligned_features = []
        
        for feat, kan_proj in zip(features, self.kan_projections):
            B, T_s, C_s = feat.shape
            
            # 1. Project channels using KAN: (B, T_s, C_s) -> (B, T_s, out_dim)
            proj_feat = kan_proj(feat)
            
            # 2. Temporally align to target_seq_len (T=40)
            # Interpolate requires (B, C, T) format
            proj_feat = proj_feat.permute(0, 2, 1)  # (B, out_dim, T_s)
            
            if T_s != self.target_seq_len:
                proj_feat = F.interpolate(
                    proj_feat, 
                    size=self.target_seq_len, 
                    mode='linear', 
                    align_corners=False
                )
                
            proj_feat = proj_feat.permute(0, 2, 1)  # (B, target_seq_len, out_dim)
            aligned_features.append(proj_feat)
            
        # 3. Dynamic Attention Fusion
        # alpha_s = softmax(beta_s)
        attn_weights = F.softmax(self.fusion_weights, dim=0)
        
        # Weighted sum across the multi-scale features
        fused_tensor = sum(weight * feat for weight, feat in zip(attn_weights, aligned_features))
        
        assert fused_tensor.shape == (B, self.target_seq_len, self.out_dim), \
            f"MS-KAN-FP Output Contract Violation: Expected (B, {self.target_seq_len}, {self.out_dim}), got {fused_tensor.shape}"
            
        return fused_tensor