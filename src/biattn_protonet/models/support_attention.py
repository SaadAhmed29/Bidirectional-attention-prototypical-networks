"""Support-side attention: a learned weighted mean replaces the plain class mean (Eq. 1).

For the K support embeddings z_1..z_K of one class:

    s_i   = w2^T ReLU(W1 z_i + b1) + b2
    alpha = softmax(s / tau)  over the K samples of the class
    c_k   = sum_i alpha_i z_i

w2 and b2 start at zero, so alpha is uniform and c_k equals the plain mean at initialisation.
With K = 1 the softmax has a single element (alpha = 1), so the module is an exact identity.
"""

import torch
import torch.nn.functional as F
from torch import nn


class SupportAttention(nn.Module):
    """Per-class softmax weighting of support embeddings."""

    def __init__(self, dim: int, hidden: int = 64, tau: float = 1.0) -> None:
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden)
        self.fc2 = nn.Linear(hidden, 1)
        self.tau = tau
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, support_emb: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """``[N, K, D]`` -> prototypes ``[N, D]`` and weights ``[N, K]`` (rows sum to 1)."""
        scores = self.fc2(F.relu(self.fc1(support_emb))).squeeze(-1)
        alpha = torch.softmax(scores / self.tau, dim=1)
        protos = (alpha.unsqueeze(-1) * support_emb).sum(dim=1)
        return protos, alpha
