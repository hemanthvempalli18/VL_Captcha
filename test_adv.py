"""
level_5_verification.py
Executes a full 7-step PGD attack against a DummyModel to verify computational 
graph integrity and tensor shape contracts.
"""

import torch
import torch.nn as nn

# Ensure you are importing from the corrected module
from utils.adversarial import PGDAttacker


class DummyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 63, kernel_size=3, padding=1)

    def forward(self, x):
        # Produce logits in shape (B, T, V)
        x = self.conv(x)          # (B, 63, 48, 320)
        x = x.mean(dim=2)         # (B, 63, 320)
        x = x.permute(0, 2, 1)    # (B, 320, 63)
        return x


def run_verification():
    model = DummyModel()

    attacker = PGDAttacker(
        surrogate_model=model,
        eps=8.0/255.0,
        alpha=2.0/255.0,
        steps=7
    )

    B = 2

    # Clean images
    images = torch.rand(B, 3, 48, 320)

    # Two target sequences of length 5
    targets = torch.randint(1, 62, (B * 5,), dtype=torch.long)

    # Individual lengths
    target_lengths = torch.full((B,), 5, dtype=torch.long)

    # Model timeline length T=320 in this dummy setup
    input_lengths = torch.full((B,), 320, dtype=torch.long)

    print("Initiating 7-Step PGD Attack...")
    adv_images = attacker.generate(
        images,
        targets,
        input_lengths,
        target_lengths
    )

    print("Clean Image Shape:      ", images.shape)
    print("Adversarial Image Shape:", adv_images.shape)

    assert adv_images.shape == images.shape, "Adversarial tensor shape mismatch!"
    assert adv_images.requires_grad == False, "Adversarial tensor leaked gradients!"
    
    # Check that a perturbation actually occurred
    assert not torch.allclose(images, adv_images), "Images were not perturbed!"

    print("Level 5 Verification Passed!")

if __name__ == "__main__":
    run_verification()