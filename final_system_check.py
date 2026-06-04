import torch
from models.kan_captcha import VLKAN

print("--- STARTING FINAL PIPELINE CODE AUDIT ---")
# 62 classes for alphanumeric; the model adds +1 for the CTC blank internally
model = VLKAN(vocab_size=62)

# Package a standard input test matrix matching the precise contract rules
mock_images = torch.randn(2, 3, 48, 320)

outputs = model(mock_images)

for key, tensor in outputs.items():
    print(f"System Node Connection: {key:<18} -> Tensor Dimensions: {list(tensor.shape)}")

# Strict assertions to guarantee the final architectural contract
assert list(outputs["logits"].shape) == [2, 40, 63], "CTC Logits shape mismatch!"
assert list(outputs["length"].shape) == [2, 8], "Length Logits shape mismatch!"
assert list(outputs["boundary"].shape) == [2, 40, 1], "Boundary Logits shape mismatch!"

print("--- ALL MODULES CONNECTED AND STRUCTURALLY CONTRACT VERIFIED ---")