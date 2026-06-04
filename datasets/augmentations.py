"""
datasets/augmentations.py
Batch-compatible data augmentation module containing explicit implementations for
geometric distortions and procedural clutter, executing natively on PyTorch tensors.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.transforms import v2

class ProceduralClutter(nn.Module):
    """
    Applies procedural Perlin-like noise and sinusoidal spline occlusions 
    directly on batched tensors.
    """
    def __init__(self, intensity: float = 0.5, num_splines: int = 4):
        super().__init__()
        self.intensity = intensity
        self.num_splines = num_splines

    def _generate_perlin_like_noise(self, x: torch.Tensor) -> torch.Tensor:
        """Generates low-res Gaussian noise and upsamples it to mimic Perlin clouds."""
        B, C, H, W = x.shape
        # Generate low-res noise
        noise = torch.randn((B, 1, H // 4, W // 4), device=x.device, dtype=x.dtype)
        # Upsample using bilinear interpolation for smooth gradients
        noise = F.interpolate(noise, size=(H, W), mode='bilinear', align_corners=False)
        # Normalize and apply
        noise = (noise - noise.min()) / (noise.max() - noise.min() + 1e-6)
        return x * (1.0 - self.intensity * noise)

    def _apply_spline_occlusions(self, x: torch.Tensor) -> torch.Tensor:
        """Draws randomized sinusoidal waves across the spatial dimensions."""
        B, C, H, W = x.shape
        device = x.device
        
        # Create coordinate grid
        y_coords, x_coords = torch.meshgrid(
            torch.linspace(0, 1, H, device=device),
            torch.linspace(0, 1, W, device=device),
            indexing='ij'
        )
        
        mask = torch.ones((B, 1, H, W), device=device)
        for _ in range(self.num_splines):
            freq = torch.empty(B, 1, 1, 1, device=device).uniform_(1.0, 5.0)
            amp = torch.empty(B, 1, 1, 1, device=device).uniform_(0.05, 0.2)
            phase = torch.empty(B, 1, 1, 1, device=device).uniform_(0, 2 * torch.pi)
            center_y = torch.empty(B, 1, 1, 1, device=device).uniform_(0.2, 0.8)
            thickness = torch.empty(B, 1, 1, 1, device=device).uniform_(0.01, 0.03)

            # Calculate wave profile
            wave = amp * torch.sin(freq * x_coords * 2 * torch.pi + phase) + center_y
            
            # Mask generation where y_coords are close to the wave
            spline_mask = torch.abs(y_coords.unsqueeze(0) - wave) < thickness
            mask = mask * (~spline_mask).float()

        # Apply black splines
        return x * mask

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x (torch.Tensor): Input images of shape (B, C, H, W) normalized to [0, 1].
        """
        x = self._generate_perlin_like_noise(x)
        x = self._apply_spline_occlusions(x)
        return x.clamp(0, 1)

class CaptchaTransformPipeline(nn.Module):
    """
    Composition of all geometric and procedural augmentations for CAPTCHA hardening.
    """
    def __init__(self):
        super().__init__()
        self.transforms = v2.Compose([
            v2.RandomRotation(degrees=(-25, 25)),
            v2.ElasticTransform(alpha=50.0, sigma=5.0),
            v2.RandomPerspective(distortion_scale=0.1, p=0.8),
            ProceduralClutter(intensity=0.3, num_splines=3)
        ])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Applies the augmentations to a batch of tensors."""
        return self.transforms(x)