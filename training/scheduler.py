import torch
from torch import optim


def create_scheduler(optimizer, args, steps_per_epoch):
    """Create learning rate scheduler."""
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=args.lr_gamma)
    return scheduler


def update_learning_rate(
    optimizer, step, warmup_steps, lr_starting, scheduler, scheduler_step, lr_min
):
    """
    Update learning rate with warmup and scheduler.

    Returns:
        current_lr: Current learning rate
    """
    if step < warmup_steps:
        # Warmup phase: linearly ramp up from 0 to lr_starting
        lr_scale = (step + 1) / warmup_steps
        current_lr = lr_starting * lr_scale
        for param_group in optimizer.param_groups:
            param_group["lr"] = current_lr
    elif step == warmup_steps:
        # End of warmup: set to target LR
        current_lr = lr_starting
        for param_group in optimizer.param_groups:
            param_group["lr"] = current_lr
    else:
        # After warmup: use scheduler
        current_lr = optimizer.param_groups[0]["lr"]
        if step % scheduler_step == 0 and step > 0:
            if optimizer.param_groups[0]["lr"] > lr_min:
                scheduler.step()

    return current_lr
