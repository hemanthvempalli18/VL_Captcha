import torch
from models.kan.kan_block import KANBlock

# Instantiate a multi-layer KAN sequence block mapping 256 -> 256 feature channels
block = KANBlock(layer_dims=[256, 256])

# Pass an active chronological matrix sequence: [Batch, Timeline, Features]
dummy_sequence = torch.randn(2, 40, 256)
processed_sequence = block(dummy_sequence)

print("Processed KAN Block Tensor Shape:", processed_sequence.shape)
assert processed_sequence.shape == (2, 40, 256), "Sequential timeline mapping corrupted inside KAN block!"
print("Level 5 Verification Passed!")