"""
utils/adversarial.py
An online 7-step Projected Gradient Descent (PGD) engine working against a 
surrogate classification model to support online Adversarial CAPTCHA Augmentation (ACA).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class PGDAttacker:
    """
    Generates adversarial examples using Projected Gradient Descent (PGD).
    Designed to maximize the CTC loss of a frozen surrogate model.
    """
    def __init__(
        self, 
        surrogate_model: nn.Module, 
        eps: float = 8.0 / 255.0, 
        alpha: float = 2.0 / 255.0, 
        steps: int = 7
    ):
        """
        Args:
            surrogate_model (nn.Module): The frozen baseline model (e.g., CRNN).
            eps (float): Maximum allowed perturbation scale (L-infinity norm).
            alpha (float): Step size per iteration.
            steps (int): Number of PGD iterations.
        """
        self.model = surrogate_model
        self.eps = eps
        self.alpha = alpha
        self.steps = steps
        
        # Ensure the surrogate is strictly in evaluation mode
        self.model.eval()
        for param in self.model.parameters():
            param.requires_grad = False
            
        # Standard PyTorch CTC loss for alignment-free adversarial gradients
        self.ctc_loss = nn.CTCLoss(blank=0, zero_infinity=True, reduction='mean')

    def generate(
        self, 
        images: torch.Tensor, 
        targets: torch.Tensor, 
        input_lengths: torch.Tensor, 
        target_lengths: torch.Tensor
    ) -> torch.Tensor:
        """
        Executes the PGD attack to find optimal adversarial perturbations.

        Args:
            images (torch.Tensor): Clean input images (B, C, H, W).
            targets (torch.Tensor): Flattened 1D tensor of true character indices.
            input_lengths (torch.Tensor): Temporal length of the model output per batch item.
            target_lengths (torch.Tensor): True character length per batch item.

        Returns:
            torch.Tensor: Adversarially perturbed images clamped to [0, 1].
        """
        # Initialize perturbation with random uniform noise inside the epsilon ball
        # Detach ensures we start with a clean leaf tensor
        delta = torch.empty_like(images).uniform_(-self.eps, self.eps).detach()

        for _ in range(self.steps):
            # 1. Enable gradient tracking for delta explicitly for this iteration
            delta.requires_grad_()
            
            # 2. Apply delta and clamp to valid image space [0, 1]
            adv_images = torch.clamp(images + delta, min=0.0, max=1.0)
            
            # 3. Forward pass through surrogate
            # Expecting surrogate to return logits of shape (B, T, V)
            logits = self.model(adv_images)
            
            # CTC expects log_probs of shape (T, B, V)
            log_probs = F.log_softmax(logits, dim=-1).transpose(0, 1)
            
            # 4. Compute loss (we want to MAXIMIZE this loss, so we calculate the gradient)
            loss = self.ctc_loss(log_probs, targets, input_lengths, target_lengths)
            
            # 5. Compute gradient of loss w.r.t delta directly
            # This avoids .backward() which might try to accumulate gradients in the model
            grad = torch.autograd.grad(loss, delta, retain_graph=False)[0]
            
            # 6. Update delta using the sign of the gradient (FGSM step)
            # Detach returns a new tensor severed from the graph, preparing it for the next loop
            delta = delta.detach() + self.alpha * grad.sign()
            
            # 7. Project delta back into the epsilon ball
            delta = torch.clamp(delta, min=-self.eps, max=self.eps)

        # Final adversarial images (detach to ensure training graph is unaffected)
        adv_images_final = torch.clamp(images + delta.detach(), min=0.0, max=1.0)
        return adv_images_final