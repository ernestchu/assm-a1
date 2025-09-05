import random
import torch
import numpy as np

def set_seed(seed=123):
    random.seed(seed)                      # Python's built-in RNG
    np.random.seed(seed)                   # Numpy RNG
    torch.manual_seed(seed)                # PyTorch RNG
    torch.cuda.manual_seed(seed)           # Current GPU
    torch.cuda.manual_seed_all(seed)       # All GPUs

