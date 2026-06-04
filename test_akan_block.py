import torch
from models.kan.a_kan_block import AKANBlock

akan_layer = AKANBlock(d_model=256, n_heads=4)
dummy_input = torch.randn(2, 40, 256)
transformer_output = akan_layer(dummy_input)

print("A-KAN Block Output Matrix Shape:", transformer_output.shape)
assert transformer_output.shape == (2, 40, 256), "Transformer sequence length mutated across A-KAN execution blocks!"
print("Level 3 Verification Passed!")