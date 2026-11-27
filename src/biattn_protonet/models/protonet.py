"""Prototypical Network with optional support-side and query-side attention.

Baseline (paper Eq. 1-2): prototype c_k = mean of the embedded support points of class k
(1/|S_k|, not the 1/N_C typo of Algorithm 1); logits = -||f(x) - c_k||^2.

The attention modules are switched on by flags, so every configuration of the study is the
same class and the same code path. The encoder is always initialised from ``init_seed``
before any attention module is created, so all configurations of one seed start from an
identical backbone.
"""

import torch
from torch import nn

from .backbone import Conv4
from .query_attention import QueryAttention
from .support_attention import SupportAttention


def squared_euclidean(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Pairwise squared Euclidean distances: ``[Q, D]`` x ``[N, D]`` -> ``[Q, N]``."""
    return (x.unsqueeze(1) - y.unsqueeze(0)).pow(2).sum(-1)


class ProtoNet(nn.Module):
    """Conv4 encoder + prototype classifier."""

    def __init__(self, hidden_channels: int = 64, image_size: int = 84, init_seed: int = 0,
                 support_attn: bool = False, support_hidden: int = 64, support_tau: float = 1.0,
                 query_attn: bool = False, query_dim: int = 64, query_heads: int = 1) -> None:
        super().__init__()
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(init_seed)
            self.encoder = Conv4(3, hidden_channels)
        self.emb_dim = self.encoder.output_dim(image_size)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(init_seed + 1)
            self.support_attn = SupportAttention(self.emb_dim, support_hidden, support_tau) if support_attn else None
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(init_seed + 2)
            self.query_attn = QueryAttention(self.emb_dim, query_dim, query_heads) if query_attn else None

    def prototypes(self, support_emb: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        """``[N, K, D]`` support embeddings -> ``[N, D]`` prototypes (and support weights)."""
        if self.support_attn is None:
            return support_emb.mean(dim=1), None
        return self.support_attn(support_emb)

    def logits_from_embeddings(self, support_emb: torch.Tensor, query_emb: torch.Tensor) -> tuple[torch.Tensor, dict]:
        """Logits ``[Q, N]`` = negative squared distance of each (refined) query to each prototype."""
        protos, alpha = self.prototypes(support_emb)
        attn = None
        if self.query_attn is not None:
            query_emb, attn = self.query_attn(query_emb, protos)
        return -squared_euclidean(query_emb, protos), {"support_weights": alpha, "query_attention": attn}

    def forward(self, support: torch.Tensor, query: torch.Tensor, n_way: int, k_shot: int) -> tuple[torch.Tensor, dict]:
        """Embed support ``[N*K, 3, H, W]`` (class-major) and query ``[Q, 3, H, W]`` images."""
        emb = self.encoder(torch.cat([support, query], dim=0))
        support_emb = emb[: n_way * k_shot].view(n_way, k_shot, -1)
        query_emb = emb[n_way * k_shot:]
        return self.logits_from_embeddings(support_emb, query_emb)


def count_parameters(module: nn.Module | None) -> int:
    """Number of trainable parameters (0 for ``None``)."""
    if module is None:
        return 0
    return sum(p.numel() for p in module.parameters() if p.requires_grad)


def parameter_breakdown(model: ProtoNet) -> dict:
    """Parameter counts of the backbone, each attention module and the total."""
    return {
        "backbone": count_parameters(model.encoder),
        "support_attn": count_parameters(model.support_attn),
        "query_attn": count_parameters(model.query_attn),
        "total": count_parameters(model),
    }


def build_model(cfg: dict) -> ProtoNet:
    """Instantiate the ProtoNet variant described by ``cfg['model']`` (seeded by ``cfg['seed']``)."""
    m = cfg["model"]
    return ProtoNet(
        hidden_channels=m["hidden_channels"], image_size=cfg["data"]["image_size"], init_seed=int(cfg["seed"]),
        support_attn=bool(m["support_attn"]), support_hidden=m["support_hidden"], support_tau=m["support_tau"],
        query_attn=bool(m["query_attn"]), query_dim=m["query_dim"], query_heads=m["query_heads"],
    )
