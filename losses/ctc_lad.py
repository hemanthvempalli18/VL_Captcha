"""
losses/ctc_lad.py
The Length-Aware Dynamic CTC Loss (LAD-CTC).
Combines traditional CTC alignment probabilities with a dynamic penalty 
derived from the length prediction branch log-probabilities.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

class LADCTCLoss(nn.Module):
    """
    Length-Aware Dynamic CTC loss function.
    Explicitly penalizes pathways using log-probabilities derived online from the 
    matching length prediction branch. Safely handles mixed-precision scaling.
    """
    def __init__(self, blank_idx: int = 0, min_len: int = 3, max_steps: int = 50000):
        super().__init__()
        # zero_infinity=True prevents infinite loss gradients from zero-prob alignments
        self.ctc_loss = nn.CTCLoss(blank=blank_idx, zero_infinity=True, reduction='none')
        self.min_len = min_len
        self.max_steps = max_steps
        self.step = 0

    def forward(
        self, 
        logits: torch.Tensor, 
        length_logits: torch.Tensor, 
        targets: torch.Tensor, 
        input_lengths: torch.Tensor, 
        target_lengths: torch.Tensor
    ) -> torch.Tensor:
        """
        Args:
            logits: CTC Head output (B, T, V+1)
            length_logits: Length Head output (B, 8)
            targets: Flattened ground truth indices
            input_lengths: Tensor of sequence lengths (B,)
            target_lengths: Tensor of target lengths (B,)
        """
        # 1. Base CTC Loss
        # Mixed-precision stability: compute log_softmax in float32
        log_probs = F.log_softmax(logits, dim=-1, dtype=torch.float32).transpose(0, 1)
        ctc_base = self.ctc_loss(log_probs, targets, input_lengths, target_lengths)
        
        # 2. Length Prior Penalty
        # Convert length logits to log-probabilities (float32 for stability)
        len_log_probs = F.log_softmax(length_logits, dim=-1, dtype=torch.float32)
        
        # Map target length to class index (e.g., length 3 -> index 0)
        len_indices = (target_lengths - self.min_len).clamp(min=0, max=length_logits.size(-1) - 1)
        
        # Extract log-prob for the true sequence length for each batch item
        selected_len_logp = len_log_probs.gather(1, len_indices.unsqueeze(1)).squeeze(1)
        
        # 3. Dynamic Annealing Factor (lambda)
        lam = min(0.5, self.step / self.max_steps)
        if self.training:
            self.step += 1
            
        # 4. Length-Aware Dynamic Formulation
        # We subtract the scaled log probability because we are minimizing the loss
        lad_ctc = ctc_base - lam * selected_len_logp
        
        return lad_ctc.mean()