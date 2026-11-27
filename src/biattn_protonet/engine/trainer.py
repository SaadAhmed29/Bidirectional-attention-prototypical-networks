"""Episodic training with Adam, step learning-rate decay and early stopping on validation."""

import os

import numpy as np
import torch
import torch.nn.functional as F

from ..data.miniimagenet import SplitData
from ..data.sampler import EpisodeSampler, episode_tensors, generate_fixed_episodes
from ..models.protonet import ProtoNet, build_model
from ..utils.config import train_way
from ..utils.logging import MetricLogger, load_json, save_json
from ..utils.seed import set_seed
from .evaluator import evaluate_episodes


def _save_checkpoint(path: str, payload: dict) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    torch.save(payload, tmp)
    os.replace(tmp, path)


def train_model(cfg: dict, splits: dict[str, SplitData], mean, std, device: torch.device,
                ckpt_dir: str, verbose: bool = True) -> tuple[ProtoNet, dict]:
    """Train one configuration and return the model restored to its best validation checkpoint.

    * Training episodes: ``train_way(cfg, shot)``-way, ``shot``-shot, ``n_query`` queries.
    * Adam (lr 1e-3), learning rate multiplied by ``lr_gamma`` every ``lr_step`` episodes.
    * Every ``val_every`` episodes the model is scored on a fixed list of 5-way validation
      episodes (validation classes only). The best checkpoint by ``early_stop_metric`` is
      kept; training stops after ``patience`` validations without improvement.
    * ``last.pt`` stores optimiser, scheduler and sampler state so an interrupted run resumes.
    """
    tc = cfg["train"]
    shot = int(tc["shot"])
    way = train_way(cfg, shot)
    seed = int(cfg["seed"])
    best_path = os.path.join(ckpt_dir, "best.pt")
    last_path = os.path.join(ckpt_dir, "last.pt")
    summary_path = os.path.join(ckpt_dir, "train_summary.json")

    set_seed(seed, tc.get("deterministic", False))
    model = build_model(cfg).to(device)

    if os.path.exists(summary_path) and os.path.exists(best_path):
        model.load_state_dict(torch.load(best_path, map_location=device)["model"])
        return model, load_json(summary_path)

    optimizer = torch.optim.Adam(model.parameters(), lr=tc["lr"], weight_decay=tc["weight_decay"])
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=tc["lr_step"], gamma=tc["lr_gamma"])
    sampler = EpisodeSampler(splits["train"].labels, way, shot, tc["n_query"], seed=seed)
    val_episodes = generate_fixed_episodes(splits["val"].labels, cfg["eval"]["n_way"], shot,
                                           cfg["eval"]["n_query"], tc["val_episodes"], tc["val_episode_seed"])
    logger = MetricLogger(os.path.join(ckpt_dir, "log.jsonl"), verbose=verbose)
    metric_name = tc["early_stop_metric"]
    if metric_name not in ("loss", "acc"):
        raise ValueError(f"early_stop_metric must be 'loss' or 'acc', got {metric_name!r}")

    state = {"episode": 0, "best_score": float("inf"), "best_episode": 0, "bad_validations": 0, "history": []}
    if os.path.exists(last_path):
        ckpt = torch.load(last_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        sampler.load_state_dict(ckpt["sampler"])
        torch.set_rng_state(ckpt["torch_rng"].cpu())
        state = ckpt["state"]
        print(f"Resuming from episode {state['episode']}")

    run_loss, run_acc, run_n = 0.0, 0.0, 0
    stopped_early = False
    train_images = splits["train"].images
    while state["episode"] < tc["max_episodes"]:
        model.train()
        ep = sampler.sample()
        support, query, targets = episode_tensors(train_images, ep, mean, std, device)
        logits, _ = model(support, query, way, shot)
        loss = F.cross_entropy(logits, targets)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        scheduler.step()
        state["episode"] += 1
        run_loss += loss.item()
        run_acc += (logits.argmax(1) == targets).float().mean().item()
        run_n += 1

        episode = state["episode"]
        if episode % tc["log_every"] == 0:
            logger.log({"episode": episode, "train_loss": run_loss / run_n, "train_acc": run_acc / run_n,
                        "lr": optimizer.param_groups[0]["lr"]})
            run_loss, run_acc, run_n = 0.0, 0.0, 0

        if episode % tc["val_every"] == 0 or episode == tc["max_episodes"]:
            res = evaluate_episodes(model, splits["val"], val_episodes, mean, std, device)
            val_loss, val_acc = float(res["loss"].mean()), float(res["acc"].mean())
            score = val_loss if metric_name == "loss" else -val_acc
            improved = score < state["best_score"]
            if improved:
                state.update(best_score=score, best_episode=episode, bad_validations=0)
                _save_checkpoint(best_path, {"model": model.state_dict(), "episode": episode,
                                             "val_loss": val_loss, "val_acc": val_acc})
            else:
                state["bad_validations"] += 1
            state["history"].append({"episode": episode, "val_loss": val_loss, "val_acc": val_acc})
            logger.log({"episode": episode, "val_loss": val_loss, "val_acc": val_acc,
                        "best_episode": state["best_episode"], "improved": improved})
            _save_checkpoint(last_path, {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                                         "scheduler": scheduler.state_dict(), "sampler": sampler.state_dict(),
                                         "torch_rng": torch.get_rng_state(), "state": state})
            if state["bad_validations"] >= tc["patience"]:
                stopped_early = True
                break

    best = torch.load(best_path, map_location=device)
    model.load_state_dict(best["model"])
    summary = {
        "train_way": way, "shot": shot, "seed": seed,
        "episodes_trained": state["episode"], "best_episode": state["best_episode"],
        "best_val_loss": best["val_loss"], "best_val_acc": best["val_acc"],
        "stopped_early": stopped_early, "early_stop_metric": metric_name,
        "val_history": state["history"],
    }
    save_json(summary, summary_path)
    if os.path.exists(last_path):
        os.remove(last_path)
    return model, summary


def history_arrays(summary: dict) -> dict[str, np.ndarray]:
    """Validation curves from a training summary."""
    h = summary.get("val_history", [])
    return {k: np.asarray([r[k] for r in h]) for k in ("episode", "val_loss", "val_acc")}
