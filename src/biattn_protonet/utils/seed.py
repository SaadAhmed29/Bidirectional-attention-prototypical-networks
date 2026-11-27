"""Seeding and device helpers."""

import random

import numpy as np
import torch


def set_seed(seed: int, deterministic: bool = False) -> None:
    """Seed Python, NumPy and PyTorch (CPU and CUDA)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = not deterministic


def get_device(prefer_cuda: bool = True) -> torch.device:
    """Return the CUDA device if available (and preferred), otherwise the CPU."""
    return torch.device("cuda" if prefer_cuda and torch.cuda.is_available() else "cpu")
