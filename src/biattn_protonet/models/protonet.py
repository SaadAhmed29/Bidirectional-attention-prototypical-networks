"""Prototypical Network with optional support-side and query-side attention.

Baseline (paper Eq. 1-2): prototype c_k = mean of the embedded support points of class k
(1/|S_k|, not the 1/N_C typo of Algorithm 1); logits = -||f(x) - c_k||^2.
"""

import torch
from torch import nn

from .backbone import Conv4


def squared_euclidean(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Pairwise squared Euclidean distances: ``[Q, D]`` x ``[N, D]`` -> ``[Q, N]``."""
    return (x.unsqueeze(1) - y.unsqueeze(0)).pow(2).sum(-1)


class ProtoNet(nn.Module):
    """Conv4 encoder + prototype classifier."""

    def __init__(self, hidden_channels: int = 64, image_size: int = 84, init_seed: int = 0) -> None:
        super().__init__()
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(init_seed)
            self.encoder = Conv4(3, hidden_channels)
        self.emb_dim = self.encoder.output_dim(image_size)

    def prototypes(self, support_emb: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        """``[N, K, D]`` support embeddings -> ``[N, D]`` prototypes (plain class means)."""
        return support_emb.mean(dim=1), None

    def logits_from_embeddings(self, support_emb: torch.Tensor, query_emb: torch.Tensor) -> tuple[torch.Tensor, dict]:
        """Logits ``[Q, N]`` = negative squared distance of each query to each prototype."""
        protos, alpha = self.prototypes(support_emb)
        return -squared_euclidean(query_emb, protos), {"support_weights": alpha}

    def forward(self, support: torch.Tensor, query: torch.Tensor, n_way: int, k_shot: int) -> tuple[torch.Tensor, dict]:
        """Embed support ``[N*K, 3, H, W]`` (class-major) and query ``[Q, 3, H, W]`` images."""
        emb = self.encoder(torch.cat([support, query], dim=0))
        support_emb = emb[: n_way * k_shot].view(n_way, k_shot, -1)
        query_emb = emb[n_way * k_shot:]
        return self.logits_from_embeddings(support_emb, query_emb)


def count_parameters(module: nn.Module) -> int:
    """Number of trainable parameters."""
    return sum(p.numel() for p in module.parameters() if p.requires_grad)
