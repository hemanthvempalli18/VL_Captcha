import torch
from losses.ctc_lad import LADCTCLoss

loss_criterion = LADCTCLoss(blank_idx=0)

# Simulate logit maps coming from your pipeline heads
dummy_ctc_logits = torch.randn(2, 40, 63)
dummy_length_logits = torch.randn(2, 8)

# Target integer sequences matching arbitrary character lengths
dummy_targets = torch.tensor([10, 24, 15, 32, 45, 12, 19, 51], dtype=torch.long)
input_lengths = torch.tensor([40, 40], dtype=torch.long)
target_lengths = torch.tensor([4, 4], dtype=torch.long)

loss = loss_criterion(dummy_ctc_logits, dummy_length_logits, dummy_targets, input_lengths, target_lengths)
print("Calculated LAD-CTC Loss Scalar Value:", loss.item())

assert not torch.isnan(loss), "Loss optimization values collapsed into NaN metrics!"
print("Level 2 Verification Passed!")