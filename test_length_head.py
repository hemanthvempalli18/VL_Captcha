import torch
from models.variable_length_deepcaptcha import VariableLengthDeepCAPTCHA

model = VariableLengthDeepCAPTCHA(vocab_size=62)
dummy_input = torch.randn(1, 3, 48, 320)
outputs = model(dummy_input)

# Extract the length prediction logits
length_scores = outputs["length"]

# Ensure scores can be passed directly to standard CrossEntropy loss functions
probs = torch.softmax(length_scores, dim=-1)
print("Length Probability Mass Vector:", probs.detach().numpy())

assert probs.shape == (1, 8), "Length prediction head array mapping fault!"
print("Level 6 Verification Passed!")