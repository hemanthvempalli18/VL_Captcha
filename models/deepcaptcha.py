"""
models/deepcaptcha.py
Classical fixed-length CAPTCHA recognition baseline (DeepCAPTCHA).
Assumes a strict a priori sequence length, mapping flattened features to N heads.
"""

import torch
import torch.nn as nn
from models.backbone.resnet import ResNet18OCR

class DeepCAPTCHA(nn.Module):
    """
    Fixed-Length Solver.
    Uses N independent classification heads for a known CAPTCHA length.
    """
    def __init__(self, vocab_size: int, fixed_length: int = 10, feature_dim: int = 512, seq_len: int = 40):
        super(DeepCAPTCHA, self).__init__()
        self.vocab_size = vocab_size
        self.fixed_length = fixed_length
        self.backbone = ResNet18OCR()
        
        # Flattened dimension = Channels * Temporal Length
        self.flat_dim = feature_dim * seq_len
        
        # N parallel classification heads
        self.heads = nn.ModuleList([
            nn.Linear(self.flat_dim, self.vocab_size) for _ in range(self.fixed_length)
        ])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        assert C == 3 and H == 48 and W == 320, \
            f"DeepCAPTCHA Input Contract Violation: Expected (B, 3, 48, 320), got {x.shape}"

        # Get sequence features (B, 40, 512)
        features = self.backbone(x)
        
        # Flatten all sequence and channel data: (B, 40 * 512)
        flattened = features.reshape(B, -1)
        
        # Pass through N independent heads and stack along sequence dimension
        # Output shape: (B, fixed_length, vocab_size)
        logits = torch.stack([head(flattened) for head in self.heads], dim=1)
        
        assert logits.shape == (B, self.fixed_length, self.vocab_size), \
            f"DeepCAPTCHA Output Contract Violation: Expected (B, {self.fixed_length}, {self.vocab_size}), got {logits.shape}"
            
        return logits