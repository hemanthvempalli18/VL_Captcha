import torch
from evaluation.metrics import Evaluator

evaluator = Evaluator()

target_string = "ABC"
deleted_string = "AB" # Missing one final character entirely

# Dummy lengths for target len 3
dummy_pred_len = torch.tensor([0])
dummy_target_len = torch.tensor([3])

evaluator.update([deleted_string], [target_string], dummy_pred_len, dummy_target_len)
res_deletion = evaluator.compute()

print("Deletion Case Character Accuracy:", res_deletion["CAcc"]) # Expected: 66.666...

assert round(res_deletion["CAcc"], 2) == 66.67, "Edit distance penalty weights tracking failure!"
print("Level 2 Verification Passed!")