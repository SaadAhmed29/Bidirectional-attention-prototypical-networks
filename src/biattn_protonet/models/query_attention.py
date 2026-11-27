"""Query-side cross-attention: each query attends over its episode's prototypes.

    q   = W_q z_query,   k_j = W_k c_j            (both projected to d dims)
    a_j = softmax_j(q . k_j / sqrt(d))
    ctx = sum_j a_j c_j                           (values are the raw prototypes)
    z'  = z_query + gamma * ctx                   (gamma is learnable, initialised to 0)

Properties:
* Each query is processed independently and attends only to prototypes, never to other
  queries, so a prediction does not depend on the rest of the query set (no transduction).
* No positional encodings and no parameters tied to the number of classes N: the module
  works for any N and permuting the classes only permutes the attention weights, leaving
  the refined query unchanged.
* gamma = 0 at initialisation makes the module an exact identity.
* With ``heads > 1`` the d dims are split into heads and the per-head attention
  distributions are averaged before forming the context.
"""

import math

import torch
from torch import nn


class QueryAttention(nn.Module):
    """Lightweight single- or multi-head cross-attention from queries to prototypes."""

    def __init__(self, dim: int, attn_dim: int = 64, heads: int = 1) -> None:
        super().__init__()
        if attn_dim % heads != 0:
            raise ValueError(f"attn_dim={attn_dim} must be divisible by heads={heads}")
        self.heads = heads
        self.head_dim = attn_dim // heads
        self.w_q = nn.Linear(dim, attn_dim, bias=False)
        self.w_k = nn.Linear(dim, attn_dim, bias=False)
        self.gamma = nn.Parameter(torch.zeros(()))

    def forward(self, query_emb: torch.Tensor, protos: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Refine ``[Q, D]`` queries with ``[N, D]`` prototypes.

        Returns the refined queries ``[Q, D]`` and attention weights ``[Q, N]``.
        """
        n_q, n_c = query_emb.shape[0], protos.shape[0]
        q = self.w_q(query_emb).view(n_q, self.heads, self.head_dim)
        k = self.w_k(protos).view(n_c, self.heads, self.head_dim)
        scores = torch.einsum("qhd,nhd->qhn", q, k) / math.sqrt(self.head_dim)
        attn = torch.softmax(scores, dim=-1).mean(dim=1)
        context = attn @ protos
        return query_emb + self.gamma * context, attn
