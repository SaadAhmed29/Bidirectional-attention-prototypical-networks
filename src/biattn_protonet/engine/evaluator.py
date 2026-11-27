"""Evaluation on fixed episode lists: per-episode accuracy, mean and 95% CI."""

import os

import numpy as np
import torch
import torch.nn.functional as F

from ..data.miniimagenet import SplitData
from ..data.sampler import Episode, episode_tensors, get_or_create_episodes
from ..utils.stats import mean_ci95


@torch.no_grad()
def evaluate_episodes(model: torch.nn.Module, split: SplitData, episodes: list[Episode], mean, std,
                      device: torch.device, collect_aux: int = 0) -> dict:
    """Score ``model`` (in eval mode, BN running statistics) on every episode.

    Returns per-episode accuracy and loss arrays; with ``collect_aux > 0`` also the attention
    outputs, targets and predictions of the first ``collect_aux`` episodes.
    """
    was_training = model.training
    model.eval()
    accs, losses, aux_records = [], [], []
    for i, ep in enumerate(episodes):
        n_way, k_shot = ep.support.shape
        support, query, targets = episode_tensors(split.images, ep, mean, std, device)
        logits, aux = model(support, query, n_way, k_shot)
        losses.append(F.cross_entropy(logits, targets).item())
        preds = logits.argmax(dim=1)
        accs.append((preds == targets).float().mean().item())
        if i < collect_aux:
            aux_records.append({
                "episode": i,
                "classes": ep.classes,
                "support_weights": None if aux["support_weights"] is None else aux["support_weights"].cpu().numpy(),
                "query_attention": None if aux["query_attention"] is None else aux["query_attention"].cpu().numpy(),
                "targets": targets.cpu().numpy(),
                "preds": preds.cpu().numpy(),
            })
    model.train(was_training)
    out = {"acc": np.asarray(accs), "loss": np.asarray(losses)}
    if collect_aux:
        out["aux"] = aux_records
    return out


def summarize(per_episode_acc: np.ndarray) -> dict:
    """Mean accuracy and 95% CI half-width."""
    mean, ci = mean_ci95(per_episode_acc)
    return {"mean_acc": mean, "ci95": ci, "n_episodes": int(len(per_episode_acc))}


def test_episode_path(cfg: dict, shot: int) -> str:
    """Location of the fixed test-episode list for ``shot`` (shared by every model and seed)."""
    e = cfg["eval"]
    name = f"test_{e['n_way']}way_{shot}shot_{e['n_query']}q_{e['n_episodes']}ep_seed{e['episode_seed']}.npz"
    return os.path.join(cfg["paths"]["results_dir"], "episodes", name)


def fixed_test_episodes(cfg: dict, split: SplitData, shot: int) -> list[Episode]:
    """Load (or create once) the fixed 600 test episodes for ``shot``."""
    e = cfg["eval"]
    return get_or_create_episodes(test_episode_path(cfg, shot), split.labels, e["n_way"], shot,
                                  e["n_query"], e["n_episodes"], e["episode_seed"])
