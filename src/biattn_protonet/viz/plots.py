"""Figures: accuracy comparison, t-SNE of embeddings, attention weights."""

import os

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import LinearSegmentedColormap

from ..data.miniimagenet import SplitData, images_to_tensor

SERIES_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
SERIES_MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*"]
TEXT_PRIMARY, TEXT_SECONDARY, GRID = "#0b0b0b", "#52514e", "#e4e3df"
SEQUENTIAL = LinearSegmentedColormap.from_list(
    "seq_blue", ["#f4f8fd", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"])
CONFIG_ORDER = ["baseline", "support_attn", "query_attn", "both"]


def _style(ax) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(GRID)
    ax.tick_params(colors=TEXT_SECONDARY, labelsize=9)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _save(fig, path: str | None) -> None:
    if path:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")


def plot_accuracy(rows: list[dict], paper_ref: dict[int, tuple[float, float]] | None = None,
                  path: str | None = None):
    """Grouped bars of mean test accuracy with 95% CI error bars, one group per shot."""
    shots = sorted({r["shot"] for r in rows})
    configs = [c for c in CONFIG_ORDER if any(r["config"] == c for r in rows)]
    width = 0.8 / max(len(configs), 1)
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    _style(ax)
    for j, cfg_name in enumerate(configs):
        xs, ys, es = [], [], []
        for i, shot in enumerate(shots):
            r = next((r for r in rows if r["shot"] == shot and r["config"] == cfg_name), None)
            if r is None or r["status"] != "done":
                continue
            xs.append(i - 0.4 + width * (j + 0.5))
            ys.append(100 * r["mean_acc"])
            es.append(100 * r["ci95"] if np.isfinite(r["ci95"]) else 0.0)
        if not xs:
            continue
        ax.bar(xs, ys, width=width - 0.03, color=SERIES_COLORS[j], label=cfg_name, zorder=2)
        ax.errorbar(xs, ys, yerr=es, fmt="none", ecolor=TEXT_PRIMARY, elinewidth=1.2, capsize=3, zorder=3)
        for x, y, e in zip(xs, ys, es):
            ax.text(x, y + e + 0.6, f"{y:.1f}", ha="center", va="bottom", fontsize=8, color=TEXT_SECONDARY)
    if paper_ref:
        for i, shot in enumerate(shots):
            if shot in paper_ref:
                y = 100 * paper_ref[shot][0]
                ax.hlines(y, i - 0.45, i + 0.45, colors=TEXT_SECONDARY, linestyles="--", linewidth=1.2, zorder=4)
                ax.text(i + 0.45, y, " paper", va="center", fontsize=8, color=TEXT_SECONDARY)
    ax.set_xticks(range(len(shots)), [f"5-way {s}-shot" for s in shots])
    ax.set_ylabel("Test accuracy (%)", color=TEXT_SECONDARY)
    ax.set_title("miniImageNet 5-way accuracy (mean ± 95% CI)", color=TEXT_PRIMARY, fontsize=11, loc="left")
    ax.legend(frameon=False, fontsize=9, ncol=len(configs), loc="upper left", bbox_to_anchor=(0, -0.1))
    _save(fig, path)
    return fig


@torch.no_grad()
def compute_embeddings(model, split: SplitData, mean, std, device: torch.device, n_classes: int = 5,
                       per_class: int = 60, seed: int = 0, batch_size: int = 200) -> tuple[np.ndarray, np.ndarray]:
    """Embed ``per_class`` random images of ``n_classes`` random classes of a split."""
    rng = np.random.default_rng(seed)
    classes = rng.choice(split.num_classes, size=min(n_classes, split.num_classes), replace=False)
    idx = np.concatenate([rng.choice(split.class_indices[c], size=min(per_class, len(split.class_indices[c])),
                                     replace=False) for c in classes])
    model.eval()
    embs = [model.encoder(images_to_tensor(split.images[idx[i:i + batch_size]], mean, std, device)).cpu()
            for i in range(0, len(idx), batch_size)]
    return torch.cat(embs).numpy(), split.labels[idx]


def plot_tsne(panels: dict[str, tuple[np.ndarray, np.ndarray]], class_names: list[str] | None = None,
              path: str | None = None, seed: int = 0):
    """Side-by-side t-SNE projections, one panel per model, coloured and shaped by class."""
    from sklearn.manifold import TSNE

    fig, axes = plt.subplots(1, len(panels), figsize=(5.2 * len(panels), 4.8), squeeze=False)
    for ax, (title, (emb, labels)) in zip(axes[0], panels.items()):
        perplexity = float(min(30, max(2, (len(emb) - 1) // 3)))
        xy = TSNE(n_components=2, perplexity=perplexity, init="pca", random_state=seed).fit_transform(emb)
        for j, c in enumerate(np.unique(labels)):
            m = labels == c
            name = class_names[c] if class_names else str(c)
            ax.scatter(xy[m, 0], xy[m, 1], s=22, color=SERIES_COLORS[j % 8], marker=SERIES_MARKERS[j % 8],
                       edgecolors="white", linewidths=0.6, label=name, alpha=0.9)
        ax.set_title(title, color=TEXT_PRIMARY, fontsize=11, loc="left")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.spines[:].set_color(GRID)
    axes[0][-1].legend(frameon=False, fontsize=8, loc="center left", bbox_to_anchor=(1.0, 0.5), title="test class")
    fig.suptitle("t-SNE of test-class embeddings", x=0.01, ha="left", color=TEXT_PRIMARY)
    _save(fig, path)
    return fig


def plot_support_weights(records: list[dict], path: str | None = None):
    """Heatmaps of support-attention weights alpha (classes x shots), one per episode."""
    recs = [r for r in records if r.get("support_weights") is not None]
    if not recs:
        return None
    fig, axes = plt.subplots(1, len(recs), figsize=(2.6 * len(recs) + 1, 3.2), squeeze=False)
    for ax, r in zip(axes[0], recs):
        w = r["support_weights"]
        im = ax.imshow(w, cmap=SEQUENTIAL, vmin=0, vmax=1, aspect="auto")
        for (i, j), v in np.ndenumerate(w):
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7,
                    color="white" if v > 0.55 else TEXT_PRIMARY)
        ax.set_title(f"episode {r['episode']}", fontsize=9, color=TEXT_PRIMARY)
        ax.set_xlabel("support sample", fontsize=8, color=TEXT_SECONDARY)
        if ax is axes[0][0]:
            ax.set_ylabel("class", fontsize=8, color=TEXT_SECONDARY)
        ax.set_xticks(range(w.shape[1]))
        ax.set_yticks(range(w.shape[0]))
        ax.tick_params(labelsize=7, colors=TEXT_SECONDARY)
    fig.colorbar(im, ax=axes[0].tolist(), shrink=0.8, label="alpha (uniform = 1/K)")
    fig.suptitle("Support-attention weights", x=0.01, ha="left", color=TEXT_PRIMARY)
    _save(fig, path)
    return fig


def plot_query_attention(records: list[dict], path: str | None = None):
    """Heatmaps of query-to-prototype attention (queries x classes); outlines mark the true class."""
    recs = [r for r in records if r.get("query_attention") is not None]
    if not recs:
        return None
    fig, axes = plt.subplots(1, len(recs), figsize=(2.8 * len(recs) + 1, 5.0), squeeze=False)
    for ax, r in zip(axes[0], recs):
        a = r["query_attention"]
        im = ax.imshow(a, cmap=SEQUENTIAL, vmin=0, vmax=1, aspect="auto", interpolation="nearest")
        for qi, t in enumerate(r["targets"]):
            ax.add_patch(plt.Rectangle((t - 0.5, qi - 0.5), 1, 1, fill=False, edgecolor="#eb6834", linewidth=1.0))
        acc = float((r["preds"] == r["targets"]).mean())
        ax.set_title(f"episode {r['episode']} (acc {100 * acc:.0f}%)", fontsize=9, color=TEXT_PRIMARY)
        ax.set_xlabel("prototype (class)", fontsize=8, color=TEXT_SECONDARY)
        if ax is axes[0][0]:
            ax.set_ylabel("query", fontsize=8, color=TEXT_SECONDARY)
        ax.set_xticks(range(a.shape[1]))
        ax.tick_params(labelsize=7, colors=TEXT_SECONDARY)
    fig.colorbar(im, ax=axes[0].tolist(), shrink=0.8, label="attention weight")
    fig.suptitle("Query-attention distributions (orange outline = true class)", x=0.01, ha="left",
                 color=TEXT_PRIMARY)
    _save(fig, path)
    return fig
