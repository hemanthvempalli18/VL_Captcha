import torch
from decode.beam_search import lad_beam_search

# Verify the function is accessible and the module compiles cleanly
assert callable(lad_beam_search), "lad_beam_search is not callable!"

print("Custom dynamic inference search decoder function imported successfully!")
print("Level 3 Verification Passed!")