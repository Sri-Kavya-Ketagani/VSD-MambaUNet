import os
import time
import torch
from torch.optim import SGD
from torch.optim.lr_scheduler import PolynomialLR

def setup_optimizer(model, config):
    return SGD(
        model.parameters(),
        lr=config.INIT_LR,
        momentum=config.MOMENTUM,
        weight_decay=config.WEIGHT_DECAY
    )

def setup_scheduler(optimizer, config):
    return PolynomialLR(
        optimizer,
        total_iters=config.NUM_EPOCHS,
        power=config.POLY_POWER
    )

def save_checkpoint(fold, epoch, model, optimizer, scheduler, metrics, config):
    state = {
        'epoch': epoch,
        'model_state': model.state_dict(),
        'optimizer_state': optimizer.state_dict(),
        'scheduler_state': scheduler.state_dict(),
        'metrics': metrics
    }
    os.makedirs(f"{config.CHECKPOINT_DIR}/fold_{fold}", exist_ok=True)
    torch.save(state, f"{config.CHECKPOINT_DIR}/fold_{fold}/epoch_{epoch}.pth")

def load_checkpoint(fold, epoch, model, optimizer, scheduler, config):
    checkpoint = torch.load(f"{config.CHECKPOINT_DIR}/fold_{fold}/epoch_{epoch}.pth", weights_only=False)
    model.load_state_dict(checkpoint['model_state'])
    optimizer.load_state_dict(checkpoint['optimizer_state'])
    scheduler.load_state_dict(checkpoint['scheduler_state'])
    return checkpoint['epoch'], checkpoint['metrics']