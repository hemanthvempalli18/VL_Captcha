"""
training/trainer.py
End-to-End Execution Engine for VariableCAPTCHA-KAN (VL-KAN).
Handles mixed-precision training, gradient accumulation, multi-task loss fusion,
adversarial augmentation (ACA), and native checkpointing.
"""

import os
import torch
import torch.nn as nn
from torch.utils.tensorboard import SummaryWriter
from typing import Dict, Optional

from utils.adversarial import PGDAttacker
from losses.ctc_lad import LADCTCLoss

class Trainer:
    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler: torch.optim.lr_scheduler.LRScheduler,
        device: torch.device,
        save_dir: str = "checkpoints",
        log_dir: str = "runs/vl_kan_experiment",
        accum_steps: int = 1,
        max_grad_norm: float = 5.0,
        alpha: float = 1.0,
        beta: float = 0.3,
        gamma: float = 0.2
    ):
        self.model = model.to(device)
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.device = device
        
        self.save_dir = save_dir
        self.accum_steps = accum_steps
        self.max_grad_norm = max_grad_norm
        
        # Multi-task loss weights
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        
        # Loss definitions
        self.lad_ctc = LADCTCLoss(blank_idx=0).to(device)
        self.ce_length = nn.CrossEntropyLoss().to(device)
        self.bce_boundary = nn.BCELoss().to(device)
        
        # Mixed Precision Scaler for bfloat16
        self.scaler = torch.cuda.amp.GradScaler()
        
        # Telemetry
        self.writer = SummaryWriter(log_dir=log_dir)
        self.global_step = 0
        
        os.makedirs(self.save_dir, exist_ok=True)

    def train_epoch(
        self, 
        epoch: int, 
        dataloader: torch.utils.data.DataLoader, 
        aca_attacker: Optional[PGDAttacker] = None
    ) -> float:
        self.model.train()
        total_loss = 0.0
        
        for batch_idx, batch in enumerate(dataloader):
            images, targets, target_lengths, input_lengths, boundaries, length_classes = [
                b.to(self.device) if isinstance(b, torch.Tensor) else b for b in batch
            ]

            # Phase III: Adversarial CAPTCHA Augmentation (ACA)
            if aca_attacker is not None:
                images = aca_attacker.generate(images, targets, input_lengths, target_lengths)

            # Mixed-Precision Forward Pass
            with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16):
                outputs = self.model(images)
                
                logits = outputs["logits"]
                len_logits = outputs["length"]
                bdy_probs = outputs["boundary"]
                
                # 1. LAD-CTC Loss (Alpha)
                loss_ctc = self.lad_ctc(logits, len_logits, targets, input_lengths, target_lengths)
                
                # 2. Length Cross-Entropy Loss (Beta)
                loss_len = self.ce_length(len_logits, length_classes)
                
                # 3. Boundary Binary Cross-Entropy Loss (Gamma)
                loss_bdy = self.bce_boundary(bdy_probs, boundaries)
                
                # Multi-Task Fusion
                loss = (self.alpha * loss_ctc) + (self.beta * loss_len) + (self.gamma * loss_bdy)
                loss = loss / self.accum_steps

            # Backward Pass with Scaler
            self.scaler.scale(loss).backward()
            
            if (batch_idx + 1) % self.accum_steps == 0:
                # Unscale before clipping
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
                
                # Optimizer Step
                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.optimizer.zero_grad(set_to_none=True)
                self.scheduler.step()
                
                self.global_step += 1
                
                # Telemetry Logging
                if self.global_step % 10 == 0:
                    self.writer.add_scalar("Train/Total_Loss", loss.item() * self.accum_steps, self.global_step)
                    self.writer.add_scalar("Train/CTC_Loss", loss_ctc.item(), self.global_step)
                    self.writer.add_scalar("Train/Length_Loss", loss_len.item(), self.global_step)
                    self.writer.add_scalar("Train/Boundary_Loss", loss_bdy.item(), self.global_step)
                    self.writer.add_scalar("Train/LR", self.scheduler.get_last_lr()[0], self.global_step)
                    
            total_loss += loss.item() * self.accum_steps

        return total_loss / len(dataloader)

    def save_checkpoint(self, epoch: int, phase: int, is_best: bool = False):
        state = {
            'epoch': epoch,
            'phase': phase,
            'global_step': self.global_step,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'scaler_state_dict': self.scaler.state_dict(),
        }
        ckpt_path = os.path.join(self.save_dir, f"vl_kan_phase{phase}_epoch{epoch}.pt")
        torch.save(state, ckpt_path)
        if is_best:
            torch.save(state, os.path.join(self.save_dir, "vl_kan_best.pt"))

    def load_checkpoint(self, filepath: str) -> Dict:
        checkpoint = torch.load(filepath, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        self.scaler.load_state_dict(checkpoint['scaler_state_dict'])
        self.global_step = checkpoint['global_step']
        return checkpoint