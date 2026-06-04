"""
models/variable_length_deepcaptcha.py
Variable-length CRNN-style baseline incorporating BiLSTMs, a Length Prediction 
Head, and a Connectionist Temporal Classification (CTC) Head.
"""

import torch
import torch.nn as nn
from typing import Dict
from models.backbone.resnet import ResNet18OCR

class VariableLengthDeepCAPTCHA(nn.Module):
    """
    Variable-Length Solver.
    Uses BiLSTMs and CTC to recognize dynamic length sequences, supported by 
    an explicit length-prediction auxiliary head.
    """
    def __init__(self, vocab_size: int, ctc_blank: int = 0, feature_dim: int = 512, hidden_size: int = 256):
        super(VariableLengthDeepCAPTCHA, self).__init__()
        
        # Standard vocab size + 1 for CTC blank token
        self.num_classes = vocab_size + 1 
        
        self.backbone = ResNet18OCR()
        
        # Sequence modeling: 2-layer Bidirectional LSTM
        self.rnn = nn.LSTM(
            input_size=feature_dim, 
            hidden_size=hidden_size, 
            num_layers=2, 
            bidirectional=True, 
            batch_first=True
        )
        
        # BiLSTM output doubles the hidden size
        rnn_out_dim = hidden_size * 2
        
        # Length Prediction Head (predicts sequence lengths 3 through 10 -> 8 classes)
        self.length_head = nn.Sequential(
            nn.Linear(rnn_out_dim, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
            nn.Linear(128, 8)
        )
        
        # CTC Token Prediction Head
        self.ctc_head = nn.Linear(rnn_out_dim, self.num_classes)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        B, C, H, W = x.shape
        assert C == 3 and H == 48 and W == 320, \
            f"VL-DeepCAPTCHA Input Contract Violation: Expected (B, 3, 48, 320), got {x.shape}"

        # CNN Features: (B, 40, 512)
        cnn_features = self.backbone(x)
        
        # BiLSTM processing: (B, 40, 512)
        rnn_features, _ = self.rnn(cnn_features)
        
        # Temporal Pooling for Length Prediction: (B, 512)
        global_features = rnn_features.mean(dim=1)
        
        # Length logits: (B, 8)
        length_logits = self.length_head(global_features)
        assert length_logits.shape == (B, 8), \
            f"Length Head Contract Violation: Expected (B, 8), got {length_logits.shape}"
        
        # CTC logits: (B, 40, num_classes)
        ctc_logits = self.ctc_head(rnn_features)
        assert ctc_logits.shape == (B, 40, self.num_classes), \
            f"CTC Head Contract Violation: Expected (B, 40, {self.num_classes}), got {ctc_logits.shape}"
            
        return {
            "logits": ctc_logits,
            "length": length_logits
        }