"""
models/backbone/resnet.py
A lightweight ResNet-18 variant configured for sequential OCR tasks.
Preserves the time-step resolution (W) while collapsing the height axis (H).
"""

import torch
import torch.nn as nn
from typing import Type, Union, List

class BasicBlock(nn.Module):
    """Standard ResNet Basic Block with optional asymmetrical stride."""
    expansion: int = 1

    def __init__(self, in_planes: int, planes: int, stride: Union[int, tuple] = 1):
        super(BasicBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=3, 
                               stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.relu = nn.ReLU(inplace=True)
        
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, 
                               stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)

        self.shortcut = nn.Sequential()
        if stride != 1 or stride != (1, 1) or in_planes != planes * self.expansion:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, planes * self.expansion, kernel_size=1, 
                          stride=stride, bias=False),
                nn.BatchNorm2d(planes * self.expansion)
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        out = self.relu(out)
        return out


class ResNet18OCR(nn.Module):
    """
    ResNet-18 variant tailored for Sequence Modeling.
    Input: (B, 3, 48, 320)
    Output: (B, 40, 512) -> Sequence length T=40, Channels=512.
    """
    def __init__(self, block: Type[BasicBlock] = BasicBlock, num_blocks: List[int] = [2, 2, 2, 2]):
        super(ResNet18OCR, self).__init__()
        self.in_planes = 64

        # Input: 48x320 -> Output: 24x160
        self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        
        # Output: 12x80
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        # Stage 1: (12x80) -> Stride 1 -> 12x80
        self.layer1 = self._make_layer(block, 64, num_blocks[0], stride=(1, 1))
        
        # Stage 2: (12x80) -> Stride (2, 2) -> 6x40 (Timeline T=40 established here)
        self.layer2 = self._make_layer(block, 128, num_blocks[1], stride=(2, 2))
        
        # Stage 3: (6x40) -> Stride (2, 1) preserves width -> 3x40
        self.layer3 = self._make_layer(block, 256, num_blocks[2], stride=(2, 1))
        
        # Stage 4: (3x40) -> Stride (2, 1) preserves width -> 2x40
        self.layer4 = self._make_layer(block, 512, num_blocks[3], stride=(2, 1))

        # Collapse remaining height to 1, preserve width 40 -> 1x40
        self.adaptive_pool = nn.AdaptiveAvgPool2d((1, None))

        self._initialize_weights()

    def _make_layer(self, block: Type[BasicBlock], planes: int, num_blocks: int, stride: Union[int, tuple]) -> nn.Sequential:
        strides = [stride] + [(1, 1)] * (num_blocks - 1)
        layers = []
        for s in strides:
            layers.append(block(self.in_planes, planes, s))
            self.in_planes = planes * block.expansion
        return nn.Sequential(*layers)

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        assert C == 3 and H == 48 and W == 320, \
            f"Backbone Input Contract Violation: Expected (B, 3, 48, 320), got {x.shape}"

        out = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)
        
        out = self.adaptive_pool(out)  # Shape: (B, 512, 1, 40)
        
        # Squeeze height and permute to (Batch, Time, Channels)
        out = out.squeeze(2).permute(0, 2, 1) 
        
        assert out.shape == (B, 40, 512), \
            f"Backbone Output Contract Violation: Expected (B, 40, 512), got {out.shape}"
            
        return out