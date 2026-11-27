"""Episodic sampling (paper Algorithm 1) and fixed evaluation-episode lists."""

import os
from dataclasses import dataclass

import numpy as np
import torch

from .miniimagenet import images_to_tensor


@dataclass
class Episode:
    """Indices of one episode into a split.

    ``support[i, j]`` / ``query[i, j]`` index the j-th support / query image of the i-th
    episode class; ``classes[i]`` is that class's label in the split.
    """

    support: np.ndarray  # [n_way, k_shot]
    query: np.ndarray    # [n_way, n_query]
    classes: np.ndarray  # [n_way]


def _class_indices(labels: np.ndarray) -> list[np.ndarray]:
    n_cls = int(labels.max()) + 1
    return [np.flatnonzero(labels == c) for c in range(n_cls)]


def sample_episode(rng: np.random.Generator, class_indices: list[np.ndarray], n_way: int,
                   k_shot: int, n_query: int) -> Episode:
    """Sample N_C classes, then disjoint support (N_S) and query (N_Q) images per class."""
    if n_way > len(class_indices):
        raise ValueError(f"n_way={n_way} exceeds the {len(class_indices)} available classes")
    classes = rng.choice(len(class_indices), size=n_way, replace=False)
    support = np.empty((n_way, k_shot), dtype=np.int64)
    query = np.empty((n_way, n_query), dtype=np.int64)
    for i, c in enumerate(classes):
        pool = class_indices[c]
        if k_shot + n_query > len(pool):
            raise ValueError(f"class {c} has {len(pool)} images, need {k_shot + n_query}")
        chosen = pool[rng.choice(len(pool), size=k_shot + n_query, replace=False)]
        support[i], query[i] = chosen[:k_shot], chosen[k_shot:]
    return Episode(support=support, query=query, classes=classes.astype(np.int64))


class EpisodeSampler:
    """Infinite stream of random training episodes with a checkpointable RNG."""

    def __init__(self, labels: np.ndarray, n_way: int, k_shot: int, n_query: int, seed: int) -> None:
        self.class_indices = _class_indices(np.asarray(labels))
        self.n_way, self.k_shot, self.n_query = n_way, k_shot, n_query
        self.rng = np.random.default_rng(seed)

    def sample(self) -> Episode:
        return sample_episode(self.rng, self.class_indices, self.n_way, self.k_shot, self.n_query)

    def state_dict(self) -> dict:
        return {"rng": self.rng.bit_generator.state}

    def load_state_dict(self, state: dict) -> None:
        self.rng.bit_generator.state = state["rng"]


def generate_fixed_episodes(labels: np.ndarray, n_way: int, k_shot: int, n_query: int,
                            n_episodes: int, seed: int) -> list[Episode]:
    """Deterministically generate an episode list (same seed -> same episodes)."""
    rng = np.random.default_rng(seed)
    class_indices = _class_indices(np.asarray(labels))
    return [sample_episode(rng, class_indices, n_way, k_shot, n_query) for _ in range(n_episodes)]


def save_episodes(episodes: list[Episode], path: str, meta: dict) -> None:
    """Save an episode list with its generation parameters to ``.npz``."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    np.savez(path, support=np.stack([e.support for e in episodes]),
             query=np.stack([e.query for e in episodes]),
             classes=np.stack([e.classes for e in episodes]),
             **{f"meta_{k}": np.asarray(v) for k, v in meta.items()})


def load_episodes(path: str) -> tuple[list[Episode], dict]:
    """Load an episode list saved by :func:`save_episodes`."""
    with np.load(path) as z:
        eps = [Episode(support=s, query=q, classes=c) for s, q, c in zip(z["support"], z["query"], z["classes"])]
        meta = {k[5:]: z[k].item() for k in z.files if k.startswith("meta_")}
    return eps, meta


def get_or_create_episodes(path: str, labels: np.ndarray, n_way: int, k_shot: int, n_query: int,
                           n_episodes: int, seed: int) -> list[Episode]:
    """Load a fixed episode list from disk, or generate and save it once.

    The stored generation parameters are checked so every model is scored on exactly the
    same episodes; a mismatch raises instead of silently regenerating.
    """
    meta = {"n_way": n_way, "k_shot": k_shot, "n_query": n_query, "n_episodes": n_episodes,
            "seed": seed, "n_images": int(len(labels))}
    if os.path.exists(path):
        episodes, stored = load_episodes(path)
        if stored != meta:
            raise ValueError(f"Episode file {path} was generated with {stored}, requested {meta}")
        return episodes
    episodes = generate_fixed_episodes(labels, n_way, k_shot, n_query, n_episodes, seed)
    save_episodes(episodes, path, meta)
    return episodes


def episode_tensors(images: np.ndarray, episode: Episode, mean, std,
                    device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Gather an episode's images and build query targets.

    Returns support images ``[N*K, 3, H, W]`` (class-major), query images ``[N*Q, 3, H, W]``
    and query targets ``[N*Q]`` in ``0..N-1`` (the class's position in the episode).
    """
    n_way, n_query = episode.query.shape
    support = images_to_tensor(images[episode.support.reshape(-1)], mean, std, device)
    query = images_to_tensor(images[episode.query.reshape(-1)], mean, std, device)
    targets = torch.arange(n_way, device=device).repeat_interleave(n_query)
    return support, query, targets
