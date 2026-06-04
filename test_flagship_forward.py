import torch
from models.kan_captcha import VLKAN

# 62 classes for alphanumeric; the module adds the CTC blank automatically
model = VLKAN(vocab_size=62)
dummy_batch_images = torch.randn(2, 3, 48, 320)

outputs = model(dummy_batch_images)
print("Flagship Pipeline System Output Nodes:", outputs.keys())

assert "logits" in outputs, "CTC predictive sequence node is missing!"
assert "length" in outputs, "Length multi-class classifier sequence node is missing!"
assert "boundary" in outputs, "Character boundary spatial tracking node is missing!"

print("CTC Logits Shape:", outputs["logits"].shape)         # Expected: (2, 40, 63)
print("Length Logits Shape:", outputs["length"].shape)      # Expected: (2, 8)
print("Boundary Logits Shape:", outputs["boundary"].shape)  # Expected: (2, 40, 1)

assert outputs["logits"].shape == (2, 40, 63), "CTC Logits shape mismatch!"
assert outputs["length"].shape == (2, 8), "Length Logits shape mismatch!"
assert outputs["boundary"].shape == (2, 40, 1), "Boundary Logits shape mismatch!"

print("Level 4 Verification Passed!")