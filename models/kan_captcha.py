"""
models/kan_captcha.py
VariableCAPTCHA-KAN (VL-KAN) End-to-End Architecture.
Assembles the CNN trunk, MS-KAN-FP, A-KAN Sequence Blocks, and multi-task heads.
"""

import torch
import torch.nn as nn
from typing import Dict

from models.backbone.resnet import ResNet18OCR  # Configured to yield intermediate maps
from models.kan.ms_kan_fp import MultiScaleKANPyramid
from models.kan.a_kan_block import AKANBlock
from models.kan.kan_layer import KANLayer

class ResNet18Extractor(ResNet18OCR):
    """
    Wrapper around the base ResNet18OCR to expose multi-scale feature maps
    while applying the crucial height collapse to form 1D sequences.
    """
    def forward(self, x: torch.Tensor) -> list:
        B = x.shape[0]
        # Base convolutions
        out = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        
        # Stage 1: (B, 64, 12, 80)
        f1 = self.layer1(out)
        # Stage 2: (B, 128, 6, 40)
        f2 = self.layer2(f1)
        # Stage 3: (B, 256, 3, 20)
        f3 = self.layer3(f2)
        
        # Height Squeeze into (Batch, Time, Channels)
        feat1 = f1.mean(dim=2).permute(0, 2, 1)  # (B, 80, 64)
        feat2 = f2.mean(dim=2).permute(0, 2, 1)  # (B, 40, 128)
        feat3 = f3.mean(dim=2).permute(0, 2, 1)  # (B, 20, 256)
        
        return [feat1, feat2, feat3]


class VLKAN(nn.Module):
    """
    Variable-Length CAPTCHA solver combining Convolutional logic with 
    Kolmogorov-Arnold Networks for extreme nonlinear distortion resilience.
    """
    # CORRECTED: Increased n_akan to 6 to deepen sequence modeling capacity
    def __init__(self, vocab_size: int, max_len: int = 10, d_model: int = 256, n_akan: int = 6):
        super(VLKAN, self).__init__()
        
        self.num_classes = vocab_size + 1  # Including CTC Blank
        self.d_model = d_model
        
        # 1. Feature Extractor
        self.backbone = ResNet18Extractor()
        
        # 2. Multi-Scale KAN Feature Pyramid
        self.fpn = MultiScaleKANPyramid(in_dims=[64, 128, 256], out_dim=d_model, target_seq_len=40)
        
        # 3. Sequence Modeling: A-KAN Blocks
        self.akan_blocks = nn.ModuleList([
            AKANBlock(d_model=d_model, n_heads=4, dropout=0.1) 
            for _ in range(n_akan)
        ])
        
        # 4. Multi-Task Heads
        
        # Length Prediction Branch: GAP -> KAN -> Logits (Classes: lengths 3 to 10 -> 8 classes)
        self.length_kan = KANLayer(in_dim=d_model, out_dim=128)
        self.length_classifier = nn.Linear(128, max_len - 2)
        
        # Character Boundary Prediction Head
        self.boundary_head = nn.Sequential(
            nn.Linear(d_model, 1),
            nn.Sigmoid()
        )
        
        # Length-Aware CTC Decoder Head
        self.ctc_head = nn.Linear(d_model, self.num_classes)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Args:
            x (torch.Tensor): Input CAPTCHA batch (B, 3, 48, 320)
            
        Returns:
            Dict containing:
                - 'logits': CTC token predictions (B, 40, V+1)
                - 'length': Sequence length logits (B, 8)
                - 'boundary': Character boundary transition probabilities (B, 40, 1)
        """
        B, C, H, W = x.shape
        assert C == 3 and H == 48 and W == 320, f"VL-KAN Input violation: {x.shape}"
        
        # 1. Extract Multi-Scale Features
        multi_scale_feats = self.backbone(x)
        
        # 2. KAN Feature Pyramid Fusion -> (B, 40, 256)
        seq_features = self.fpn(multi_scale_feats)
        
        # 3. Attention-Augmented KAN Processing
        for block in self.akan_blocks:
            seq_features = block(seq_features)
            
        # 4. Length Branch Execution
        # Global Average Pool over Time: (B, 40, 256) -> (B, 256)
        global_feat = seq_features.mean(dim=1)
        len_features = torch.relu(self.length_kan(global_feat))
        length_logits = self.length_classifier(len_features)  # (B, 8)
        
        # 5. Boundary Branch Execution
        boundary_probs = self.boundary_head(seq_features)     # (B, 40, 1)
        
        # 6. CTC Branch Execution
        ctc_logits = self.ctc_head(seq_features)              # (B, 40, num_classes)
        
        return {
            "logits": ctc_logits,
            "length": length_logits,
            "boundary": boundary_probs
        }