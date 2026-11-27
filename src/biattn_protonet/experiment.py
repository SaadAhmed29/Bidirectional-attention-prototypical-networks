"""Ablation orchestration: resumable runs, result files, aggregation and the results table.

Layout of saved results (one directory per run)::

    <results_dir>/<shot>shot/<config>/seed<seed>/result.json   # summary + per-episode accuracies
    <results_dir>/episodes/test_5way_<shot>shot_...npz           # the fixed test episodes
    <checkpoint_dir>/<shot>shot/<config>/seed<seed>/best.pt

A run whose ``result.json`` exists is skipped, so an interrupted ablation can simply be
restarted. Every number in the results table is read from these files.
"""

import datetime
import glob
import hashlib
import os
import re

import numpy as np
import torch

from .data.miniimagenet import SplitData
from .engine.evaluator import evaluate_episodes, fixed_test_episodes, summarize, test_episode_path
from .engine.trainer import train_model
from .models.protonet import ProtoNet, build_model, parameter_breakdown
from .utils.config import CONFIG_NAMES, config_for_run, train_way
from .utils.logging import load_json, save_json
from .utils.stats import format_pct, mean_ci95, paired_difference

PAPER_TABLE2 = {1: (0.4942, 0.0078), 5: (0.6820, 0.0066)}

# Configurations that are mathematically identical to another one at a given shot and are
# therefore not trained separately: with K = 1 the support softmax has a single element.
EQUIVALENT_RUNS = {
    (1, "support_attn"): ("baseline", "same as baseline (support attention is an identity at 1-shot)"),
    (1, "both"): ("query_attn", "same as query_attn (support attention is an identity at 1-shot)"),
}

README_START = "<!-- RESULTS:START -->"
README_END = "<!-- RESULTS:END -->"


def run_dir(root: str, config_name: str, shot: int, seed: int) -> str:
    """Directory of one run under ``root``."""
    return os.path.join(root, f"{shot}shot", config_name, f"seed{seed}")


def result_path(cfg: dict, config_name: str, shot: int, seed: int) -> str:
    return os.path.join(run_dir(cfg["paths"]["results_dir"], config_name, shot, seed), "result.json")


def planned_runs(cfg: dict) -> list[tuple[int, str, int]]:
    """(shot, config, seed) triples to train, skipping configurations equivalent to another."""
    runs = []
    for shot in cfg["experiment"]["shots"]:
        for name in cfg["experiment"]["configs"]:
            if (int(shot), name) in EQUIVALENT_RUNS:
                continue
            for seed in cfg["experiment"]["seeds"]:
                runs.append((int(shot), name, int(seed)))
    return runs


def episodes_digest(episodes) -> str:
    """Short hash identifying an episode list (stored with each result to verify pairing)."""
    h = hashlib.sha256()
    for e in episodes:
        h.update(np.ascontiguousarray(e.support).tobytes())
        h.update(np.ascontiguousarray(e.query).tobytes())
    return h.hexdigest()[:16]


def run_single(cfg: dict, config_name: str, shot: int, seed: int, splits: dict[str, SplitData], mean, std,
               device: torch.device, verbose: bool = True) -> dict:
    """Train (or resume) and evaluate one configuration; skip if its result file exists."""
    path = result_path(cfg, config_name, shot, seed)
    if os.path.exists(path):
        print(f"[skip] {shot}-shot {config_name} seed {seed}: {path} exists")
        return load_json(path)
    rc = config_for_run(cfg, config_name, shot, seed)
    ckpt_dir = run_dir(cfg["paths"]["checkpoint_dir"], config_name, shot, seed)
    print(f"[run] {shot}-shot {config_name} seed {seed} (train way {train_way(rc, shot)})")
    model, train_summary = train_model(rc, splits, mean, std, device, ckpt_dir, verbose=verbose)
    episodes = fixed_test_episodes(rc, splits["test"], shot)
    res = evaluate_episodes(model, splits["test"], episodes, mean, std, device)
    result = {
        "config": config_name, "shot": shot, "seed": seed,
        **summarize(res["acc"]),
        "test_loss": float(res["loss"].mean()),
        "params": parameter_breakdown(model),
        "train": {k: v for k, v in train_summary.items() if k != "val_history"},
        "model_cfg": rc["model"], "train_cfg": rc["train"], "eval_cfg": rc["eval"],
        "test_episodes": os.path.basename(test_episode_path(rc, shot)),
        "test_episodes_digest": episodes_digest(episodes),
        "smoke": bool(cfg.get("smoke", False)), "synthetic_data": bool(cfg["data"].get("synthetic", False)),
        "finished_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "per_episode_acc": [float(a) for a in res["acc"]],
    }
    save_json(result, path)
    print(f"[done] {shot}-shot {config_name} seed {seed}: {format_pct(result['mean_acc'], result['ci95'])}")
    return result


def run_ablation(cfg: dict, splits: dict[str, SplitData], mean, std, device: torch.device,
                 verbose: bool = True) -> list[dict]:
    """Run every planned (shot, config, seed); baselines first so they are available for pairing."""
    order = sorted(planned_runs(cfg), key=lambda r: (r[0], r[1] != "baseline", r[2]))
    return [run_single(cfg, name, shot, seed, splits, mean, std, device, verbose) for shot, name, seed in order]


def load_trained_model(cfg: dict, config_name: str, shot: int, seed: int, device: torch.device) -> ProtoNet:
    """Rebuild a configuration and load its best checkpoint."""
    rc = config_for_run(cfg, config_name, shot, seed)
    model = build_model(rc).to(device)
    ckpt = os.path.join(run_dir(cfg["paths"]["checkpoint_dir"], config_name, shot, seed), "best.pt")
    model.load_state_dict(torch.load(ckpt, map_location=device)["model"])
    return model.eval()


# ---------------------------------------------------------------------------- aggregation


def collect_results(results_dir: str) -> dict[tuple[int, str], dict[int, dict]]:
    """All saved results as ``{(shot, config): {seed: result}}``."""
    out: dict[tuple[int, str], dict[int, dict]] = {}
    for path in glob.glob(os.path.join(results_dir, "*shot", "*", "seed*", "result.json")):
        r = load_json(path)
        out.setdefault((int(r["shot"]), r["config"]), {})[int(r["seed"])] = r
    return out


def param_counts(cfg: dict) -> dict[str, dict]:
    """Parameter breakdown of each configuration (computed by instantiating the models)."""
    return {name: parameter_breakdown(build_model(config_for_run(cfg, name, 1, 0))) for name in CONFIG_NAMES}


def aggregate(cfg: dict, results: dict | None = None) -> list[dict]:
    """One summary row per (shot, configuration).

    Across seeds, per-episode accuracies are averaged over seeds and the 95% CI is taken over
    the fixed test episodes; per-seed means are reported alongside. The paired difference
    uses only seeds present for both the model and the baseline.
    """
    results = collect_results(cfg["paths"]["results_dir"]) if results is None else results
    params = param_counts(cfg)
    rows = []
    for shot in cfg["experiment"]["shots"]:
        shot = int(shot)
        base_runs = results.get((shot, "baseline"), {})
        for name in cfg["experiment"]["configs"]:
            row = {"shot": shot, "config": name, "params": params[name]["total"],
                   "train_way": train_way(cfg, shot), "status": "pending", "note": ""}
            if (shot, name) in EQUIVALENT_RUNS:
                target, note = EQUIVALENT_RUNS[(shot, name)]
                row.update(status="equivalent", note=note, equivalent_to=target)
                rows.append(row)
                continue
            runs = results.get((shot, name), {})
            if not runs:
                rows.append(row)
                continue
            seeds = sorted(runs)
            digests = {runs[s]["test_episodes_digest"] for s in seeds}
            if len(digests) != 1:
                raise ValueError(f"{shot}-shot {name}: seeds were evaluated on different test episodes")
            acc = np.stack([runs[s]["per_episode_acc"] for s in seeds]).mean(axis=0)
            mean, ci = mean_ci95(acc)
            seed_means = [runs[s]["mean_acc"] for s in seeds]
            row.update(status="done", seeds=seeds, mean_acc=mean, ci95=ci, seed_means=seed_means,
                       seed_std=float(np.std(seed_means, ddof=1)) if len(seeds) > 1 else None,
                       smoke=any(runs[s].get("smoke") for s in seeds))
            common = [s for s in seeds if s in base_runs]
            if name != "baseline" and common:
                if {base_runs[s]["test_episodes_digest"] for s in common} != digests:
                    raise ValueError(f"{shot}-shot {name}: baseline used different test episodes")
                m = np.stack([runs[s]["per_episode_acc"] for s in common]).mean(axis=0)
                b = np.stack([base_runs[s]["per_episode_acc"] for s in common]).mean(axis=0)
                row["paired"] = {**paired_difference(m, b), "seeds": common}
            rows.append(row)
    return rows


def results_table_markdown(cfg: dict, rows: list[dict] | None = None) -> str:
    """Markdown results table generated from result files, with the paper's Table 2 rows."""
    rows = aggregate(cfg) if rows is None else rows
    lines = [
        "| Shot | Configuration | Params | Train way | Seeds | 5-way test accuracy (95% CI) | Paired Δ vs baseline (95% CI) |",
        "|---|---|---:|---:|---|---|---|",
    ]
    for shot in cfg["experiment"]["shots"]:
        ref = PAPER_TABLE2.get(int(shot))
        if ref:
            lines.append(f"| {shot} | Paper, Table 2 (ProtoNet) | – | {30 if int(shot) == 1 else 20} | – | "
                         f"{format_pct(*ref)} | – |")
        for r in (r for r in rows if r["shot"] == int(shot)):
            if r["status"] == "equivalent":
                acc, diff, seeds = f"*{r['note']}*", "–", "–"
            elif r["status"] == "pending":
                acc, diff, seeds = "*not run yet*", "–", "–"
            else:
                acc = format_pct(r["mean_acc"], r["ci95"])
                if r.get("smoke"):
                    acc += " (smoke)"
                seeds = ",".join(str(s) for s in r["seeds"])
                p = r.get("paired")
                diff = "–" if r["config"] == "baseline" else (
                    format_pct(p["mean_diff"], p["ci95"], signed=True) if p else "*baseline missing*")
            lines.append(f"| {shot} | {r['config']} | {r['params']:,} | {r['train_way']} | {seeds} | {acc} | {diff} |")
    lines.append("")
    lines.append(f"Test: {cfg['eval']['n_way']}-way, {cfg['eval']['n_query']} queries per class, "
                 f"{cfg['eval']['n_episodes']} fixed episodes shared by all models "
                 f"(seed {cfg['eval']['episode_seed']}). With several seeds, per-episode accuracies are "
                 "averaged over seeds before computing the CI.")
    return "\n".join(lines)


def update_readme(readme_path: str, table_md: str) -> None:
    """Replace the block between the results markers of the README with ``table_md``."""
    with open(readme_path, "r", encoding="utf-8") as f:
        text = f.read()
    pattern = re.compile(re.escape(README_START) + r".*?" + re.escape(README_END), re.S)
    if not pattern.search(text):
        raise ValueError(f"{readme_path} has no {README_START} ... {README_END} block")
    text = pattern.sub(lambda _: f"{README_START}\n{table_md}\n{README_END}", text)
    with open(readme_path, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
