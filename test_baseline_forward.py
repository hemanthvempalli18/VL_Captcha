# import torch
# from models.variable_length_deepcaptcha import VariableLengthDeepCAPTCHA

# model = VariableLengthDeepCAPTCHA(vocab_size=62)

# # Pass an image batch tensor [Batch, Channels, Height, Width]
# dummy_images = torch.randn(2, 3, 48, 320)

# outputs = model(dummy_images)
# print("Output dictionary components:", outputs.keys())

import torch
from models.variable_length_deepcaptcha import VariableLengthDeepCAPTCHA

model = VariableLengthDeepCAPTCHA(vocab_size=62)
dummy_images = torch.randn(2, 3, 48, 320)
outputs = model(dummy_images)

# Use the exact dictionary keys returned by the model
ctc_logits = outputs["logits"]
length_logits = outputs["length"]

print("CTC Logits Shape [Batch, Time, Vocab]:", ctc_logits.shape)
print("Length Logits Shape [Batch, LengthClasses]:", length_logits.shape)

# vocab_size=62 + 1 blank token = 63 classes
assert ctc_logits.shape == (2, 40, 63), f"CTC Shape contract broken! Found: {ctc_logits.shape}"
assert length_logits.shape == (2, 8), f"Length head output must span exactly 8 classes! Found: {length_logits.shape}"
print("Level 4 Verification Passed!")