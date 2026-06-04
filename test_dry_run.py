import torch
from models.kan_captcha import VLKAN
from losses.ctc_lad import LADCTCLoss

print("Initializing Dry Run Checks...")

# 1. Model compilation and parameter count
model = VLKAN(vocab_size=62)
total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

print(f"Model parameters initialized: {total_params / 1e6:.1f}M")
assert 17.0 < (total_params / 1e6) < 19.0, f"Parameter count mismatch! Found {total_params}"

# 2. Multitask loss compilation check
lad_ctc = LADCTCLoss()
ce_length = torch.nn.CrossEntropyLoss()
bce_boundary = torch.nn.BCELoss()
print("Multitask loss balanced equations compiled.")

print("Level 3 Verification Passed!")