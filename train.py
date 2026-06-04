"""
train.py
Execution script for the Three-Phase Learning Curriculum of VL-KAN.
Phase I: Short numeric sequences (Lengths 3-5)
Phase II: Extended numeric sequences (Lengths 3-10)
Phase III: Full alphanumeric challenges with Adversarial CAPTCHA Augmentation (ACA)
"""

import torch
import torchvision.transforms.functional as TF
from torch.utils.data import Dataset, DataLoader
import numpy as np

from models.kan_captcha import VLKAN
from models.variable_length_deepcaptcha import VariableLengthDeepCAPTCHA
from utils.adversarial import PGDAttacker
from datasets.captcha_generator import CaptchaGenerator
from datasets.augmentations import CaptchaTransformPipeline
from training.trainer import Trainer

class CaptchaDataset(Dataset):
    """
    Native PyTorch Dataset wrapping the procedural CaptchaGenerator and 
    creating the structured ground truth tensors required for multi-task heads.
    """
    def __init__(self, mode: str, min_len: int, max_len: int, epoch_size: int = 10000, T: int = 40):
        self.generator = CaptchaGenerator(mode=mode, min_len=min_len, max_len=max_len)
        self.epoch_size = epoch_size
        self.T = T
        self.transform = CaptchaTransformPipeline()

    def __len__(self):
        return self.epoch_size

    def __getitem__(self, idx):
        img_pil, text, length = self.generator.generate()
        
        # Convert PIL to Tensor and apply geometric/procedural augmentations
        img_tensor = TF.to_tensor(img_pil)
        img_tensor = self.transform(img_tensor)
        
        # CTC Targets
        targets = torch.tensor(self.generator.vocab.encode(text), dtype=torch.long)
        
        # Length classes (e.g., length 3 -> class 0)
        length_class = torch.tensor(length - 3, dtype=torch.long)
        
        # Sequence constants
        input_length = torch.tensor(self.T, dtype=torch.long)
        target_length = torch.tensor(length, dtype=torch.long)
        
        # Soft boundary targets (approximating transition points across T=40)
        boundaries = torch.zeros((self.T, 1), dtype=torch.float32)
        step = self.T / length
        for i in range(1, length):
            idx_pos = min(int(i * step), self.T - 1)
            boundaries[idx_pos] = 1.0 
            if idx_pos > 0:
                boundaries[idx_pos - 1] = 0.5
            if idx_pos < self.T - 1:
                boundaries[idx_pos + 1] = 0.5
                
        return img_tensor, targets, target_length, input_length, boundaries, length_class

def collate_fn(batch):
    images, targets, target_lengths, input_lengths, boundaries, length_classes = zip(*batch)
    images = torch.stack(images, dim=0)
    targets = torch.cat(targets, dim=0) # Flattened for CTC Loss
    target_lengths = torch.stack(target_lengths, dim=0)
    input_lengths = torch.stack(input_lengths, dim=0)
    boundaries = torch.stack(boundaries, dim=0)
    length_classes = torch.stack(length_classes, dim=0)
    return images, targets, target_lengths, input_lengths, boundaries, length_classes

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Initializing VL-KAN Pipeline on {device}...")

    # Phase 3 Vocab Size dictates the model capacity (Alphanumeric = 62)
    model = VLKAN(vocab_size=62).to(device)
    
    # Optimizer and Scheduler
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.05)
    epochs = 120
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)

    # Initialize Trainer
    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        device=device,
        accum_steps=2,
        max_grad_norm=5.0,
        alpha=1.0, beta=0.3, gamma=0.2
    )

    # Surrogate setup for Phase III ACA
    surrogate = VariableLengthDeepCAPTCHA(vocab_size=62).to(device)
    aca_attacker = PGDAttacker(surrogate_model=surrogate, eps=8.0/255.0, alpha=2.0/255.0, steps=7)

    # --- THE CURRICULUM ---
    phases = [
        {"phase": 1, "epochs": 20, "mode": "numeric", "min_len": 3, "max_len": 5, "aca": False},
        {"phase": 2, "epochs": 40, "mode": "numeric", "min_len": 3, "max_len": 10, "aca": False},
        {"phase": 3, "epochs": 60, "mode": "alphanumeric", "min_len": 3, "max_len": 10, "aca": True}
    ]

    current_epoch = 0
    for phase_cfg in phases:
        print(f"\n--- Entering Phase {phase_cfg['phase']} Curriculum ---")
        print(f"Mode: {phase_cfg['mode'].upper()} | Lengths: {phase_cfg['min_len']}-{phase_cfg['max_len']} | ACA: {phase_cfg['aca']}")
        
        dataset = CaptchaDataset(
            mode=phase_cfg['mode'], 
            min_len=phase_cfg['min_len'], 
            max_len=phase_cfg['max_len'], 
            epoch_size=10240  # Sample epoch dimension
        )
        dataloader = DataLoader(dataset, batch_size=128, shuffle=True, collate_fn=collate_fn, num_workers=4, pin_memory=True)
        
        active_attacker = aca_attacker if phase_cfg['aca'] else None
        
        for epoch in range(phase_cfg['epochs']):
            current_epoch += 1
            loss = trainer.train_epoch(current_epoch, dataloader, aca_attacker=active_attacker)
            print(f"Epoch {current_epoch:03d} | Phase {phase_cfg['phase']} | Average Loss: {loss:.4f}")
            
            # Save periodic checkpoints
            if current_epoch % 10 == 0:
                trainer.save_checkpoint(epoch=current_epoch, phase=phase_cfg['phase'])

    print("\nTraining Suite Execution Complete. Final state saved.")
    trainer.save_checkpoint(epoch=current_epoch, phase=3, is_best=True)

if __name__ == "__main__":
    main()