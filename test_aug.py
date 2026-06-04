import torch

from datasets.augmentations import CaptchaTransformPipeline

aug = CaptchaTransformPipeline()

dummy_batch = torch.randn(2, 3, 48, 320)

augmented_batch = aug(dummy_batch)

print("Augmented Batch Tensor Shape:", augmented_batch.shape)

assert augmented_batch.shape == (2, 3, 48, 320), \
    "Augmentation pipeline modified spatial tensor contracts!"

print("Level 4 Verification Passed!")