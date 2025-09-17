import torch

training_impedence_alpha = None
training_envnum = None
training_device = None
training_force_dim = 1
training_action_dt = 0

def set_training_impedence_alpha(alpha: torch.Tensor):
    """Set the training impedence alpha."""
    global training_impedence_alpha
    training_impedence_alpha = alpha

def get_training_impedence_alpha() -> torch.Tensor:
    """Get the training impedence alpha."""
    global training_impedence_alpha
    return training_impedence_alpha
