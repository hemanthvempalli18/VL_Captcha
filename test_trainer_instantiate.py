import torch
from models.kan_captcha import VLKAN
from training.trainer import Trainer

device = torch.device("cpu")
# Initialize the model for alphanumeric configuration
model = VLKAN(vocab_size=62)

# Mock optimizer and scheduler required by the Trainer
optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=120)

trainer = Trainer(
    model=model,
    optimizer=optimizer,
    scheduler=scheduler,
    device=device
)

print("Multi-task optimization trainer successfully instantiated!")
print("Level 2 Verification Passed!")