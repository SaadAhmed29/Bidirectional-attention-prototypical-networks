"""Assemble the standalone Colab notebook ``train_colab.ipynb`` from the package sources.

The notebook's code cells are the modules in ``src/biattn_protonet/`` with their
package-internal imports removed (all modules then live in one namespace), and its
configuration cell embeds ``configs/default.yaml`` verbatim. The package is therefore the
single source of truth and the notebook never imports it.

Usage:
    python scripts/build_notebook.py            # write train_colab.ipynb
    python scripts/build_notebook.py --check    # fail if the committed notebook is stale
    python scripts/build_notebook.py --execute-smoke   # build a CPU/synthetic variant and run it
"""

import argparse
import ast
import os
import re
import sys
import tempfile

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PKG = os.path.join(ROOT, "src", "biattn_protonet")
OUT = os.path.join(ROOT, "train_colab.ipynb")

# (module path relative to the package, markdown shown above its cell)
MODULE_CELLS = {
    "data": [
        ("data/miniimagenet.py",
         "### Data: split verification, caching and loading\n"
         "Pinned Ravi & Larochelle class lists and CSV hashes, image-folder resolution, the uint8 "
         "cache builder, synthetic data for quick checks, and the uint8 → normalised tensor helper."),
    ],
    "code": [
        ("utils/config.py", "### Configuration helpers\nSmoke/quick-run overrides, dotted overrides and the "
                            "mapping from configuration names to the two attention flags."),
        ("utils/seed.py", "### Seeding"),
        ("utils/stats.py", "### Statistics\nMean with 95% CI (1.96·std/√n) and paired differences over the "
                           "same episodes."),
        ("utils/logging.py", "### Logging and JSON helpers"),
        ("data/sampler.py", "### Episodic sampler\nPaper Algorithm 1: N_C classes, then disjoint support and "
                            "query images per class. Also the fixed evaluation-episode lists."),
        ("models/backbone.py", "### Conv4 backbone\nFour blocks of Conv(3×3, 64) → BN → ReLU → MaxPool(2); "
                               "84×84 inputs give 1,600-dim embeddings."),
        ("models/support_attention.py", "### Support-side attention\nA learned softmax weighting of each "
                                        "class's support embeddings replaces the plain mean. Zero-initialised "
                                        "output layer → uniform weights → plain mean at the start."),
        ("models/query_attention.py", "### Query-side cross-attention\nEach query attends over the episode's "
                                      "prototypes only (never other queries) and is refined as "
                                      "z + γ·context with γ initialised to 0."),
        ("models/protonet.py", "### Prototypical Network\nSquared Euclidean logits (paper Eq. 1-2) with both "
                               "attention modules behind flags, so every configuration shares one code path."),
        ("engine/evaluator.py", "### Evaluator\nEval-mode BN, fixed episode lists, per-episode accuracies."),
        ("engine/trainer.py", "### Trainer\nAdam 1e-3, halved every 2,000 episodes, validation on the 16 "
                              "validation classes, early stopping and resumable checkpoints."),
        ("experiment.py", "### Experiment runner\nResumable runs (a configuration whose result file exists "
                          "is skipped), aggregation over seeds, paired statistics and the results table."),
        ("viz/plots.py", "### Plotting"),
    ],
}

_INTERNAL = re.compile(r"^(biattn_protonet)(\.|$)")


def strip_internal_imports(source: str, path: str) -> str:
    """Remove relative and ``biattn_protonet`` imports (handles multi-line imports)."""
    tree = ast.parse(source)
    drop: set[int] = set()
    for node in tree.body:
        internal = (isinstance(node, ast.ImportFrom) and (node.level > 0 or _INTERNAL.match(node.module or ""))) or \
                   (isinstance(node, ast.Import) and any(_INTERNAL.match(a.name) for a in node.names))
        if internal:
            drop.update(range(node.lineno, node.end_lineno + 1))
    lines = [ln for i, ln in enumerate(source.splitlines(), start=1) if i not in drop]
    text = "\n".join(lines)
    text = re.sub(r"\n{3,}(?=\n)", "\n\n", text)  # collapse gaps left by removed imports
    text = re.sub(r"\n{4,}", "\n\n\n", text).strip() + "\n"
    if "biattn_protonet" in "".join(ln for ln in lines if ln.lstrip().startswith(("import", "from"))):
        raise RuntimeError(f"{path}: package import survived stripping")
    return text


def module_cell(rel: str) -> str:
    path = os.path.join(PKG, rel)
    with open(path, "r", encoding="utf-8") as f:
        src = f.read()
    return f"# Source: src/biattn_protonet/{rel}\n" + strip_internal_imports(src, path)


def config_cell(yaml_text: str, overrides: dict | None = None) -> str:
    values = {
        "QUICK_RUN": "False",
        "SEEDS": "[0]",
        "REQUIRE_GPU": "True",
        "USE_SYNTHETIC_DATA": "False",
        "USE_DRIVE": "True",
        "DRIVE_DIR": '"/content/drive/MyDrive/biattn_protonet"',
        "LOCAL_DIR": '"/content/biattn_protonet"',
    }
    values.update(overrides or {})
    if '"""' in yaml_text:
        raise ValueError("config YAML must not contain triple quotes")
    return f'''# ===================== Configuration (everything downstream reads from here) =====================
QUICK_RUN = {values["QUICK_RUN"]}            # True: tiny episodes and few steps to check the whole pipeline in minutes
SEEDS = {values["SEEDS"]}                 # training seeds, e.g. [0, 1, 2]; results are aggregated across seeds
REQUIRE_GPU = {values["REQUIRE_GPU"]}          # assert a GPU runtime (set False only to try the pipeline on CPU)
USE_SYNTHETIC_DATA = {values["USE_SYNTHETIC_DATA"]}   # True: random class-structured images instead of miniImageNet

# ---- Paths ----
USE_DRIVE = {values["USE_DRIVE"]}            # keep cache, checkpoints and results on Google Drive
DRIVE_DIR = {values["DRIVE_DIR"]}
LOCAL_DIR = {values["LOCAL_DIR"]}  # used when Drive is unavailable
# miniImageNet source. Either a folder that holds the images (see the data section) ...
RAW_DATA_DIR = None                 # default: <base>/miniImageNet
# ... or an archive (.zip / .tar / .tar.gz) of that folder, extracted to fast local disk first.
RAW_ARCHIVE = None                  # e.g. f"{{DRIVE_DIR}}/mini-imagenet.zip"

# ---- Hyperparameters: verbatim copy of configs/default.yaml (paper settings) ----
# 30-way 1-shot / 20-way 5-shot training, 15 queries, Adam 1e-3 halved every 2,000 episodes,
# 5-way test on 600 fixed episodes. The `smoke` block is what QUICK_RUN applies.
CONFIG_YAML = """
{yaml_text.strip()}
"""
'''


ENV_CELL = '''import importlib, os, subprocess, sys

# Install anything Colab does not already provide (all standard PyPI packages).
for pip_name, module in [("pyyaml", "yaml"), ("scikit-learn", "sklearn"), ("matplotlib", "matplotlib"),
                         ("pillow", "PIL"), ("tqdm", "tqdm")]:
    try:
        importlib.import_module(module)
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pip_name])

import numpy as np
import torch
import yaml

if REQUIRE_GPU:
    assert torch.cuda.is_available(), "No GPU found: Runtime > Change runtime type > GPU (or set REQUIRE_GPU = False)."
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("PyTorch", torch.__version__, "| device:", DEVICE,
      "|", torch.cuda.get_device_name(0) if DEVICE.type == "cuda" else "CPU")
torch.manual_seed(SEEDS[0]); np.random.seed(SEEDS[0])
'''

DRIVE_CELL = '''BASE_DIR = LOCAL_DIR
if USE_DRIVE:
    try:
        from google.colab import drive
        drive.mount("/content/drive")
        BASE_DIR = DRIVE_DIR
    except ImportError:
        print("Not running in Colab: using", LOCAL_DIR)
RAW_DATA_DIR = RAW_DATA_DIR or os.path.join(BASE_DIR, "miniImageNet")
CACHE_DIR = os.path.join(BASE_DIR, "cache")
RUN_DIR = os.path.join(BASE_DIR, "quick_run" if QUICK_RUN else "runs")   # quick runs never mix with real ones
RESULTS_DIR = os.path.join(RUN_DIR, "results")
CHECKPOINT_DIR = os.path.join(RUN_DIR, "checkpoints")
FIGURES_DIR = os.path.join(RUN_DIR, "figures")
for d in (BASE_DIR, CACHE_DIR, RESULTS_DIR, CHECKPOINT_DIR, FIGURES_DIR):
    os.makedirs(d, exist_ok=True)
print("cache:", CACHE_DIR, "\\nresults:", RESULTS_DIR, "\\ncheckpoints:", CHECKPOINT_DIR)
'''

DATA_MD = '''## 4. Data

**Split.** The Ravi & Larochelle split (64 train / 16 validation / 20 test classes, 600 images each, 84×84).
The split CSVs are downloaded from the Meta-Learner LSTM repository
(`https://raw.githubusercontent.com/twitter/meta-learning-lstm/master/data/miniImagenet/{train,val,test}.csv`)
and checked against pinned SHA-256 hashes and class lists.

**Images.** miniImageNet images are not redistributed here. Obtain them yourself (e.g. the image folder distributed
with the Ravi & Larochelle split, or build it from ILSVRC-2012 under the ImageNet terms of use) and put them on
Drive in one of these layouts inside `RAW_DATA_DIR` (or set `RAW_ARCHIVE` to a zip/tar of the folder):

```
RAW_DATA_DIR/images/n0153282900000005.jpg ...          # flat, file names as in the split CSVs (exact match)
RAW_DATA_DIR/{train,val,test}/<wnid>/*.jpg              # or one folder per class, 600 images each
```

The cell below builds the uint8 cache (about 1.3 GB) once and skips this step when the cache exists.
Images that are not 84×84 are resized with Lanczos filtering.'''

PREPARE_CELL = '''if USE_SYNTHETIC_DATA:
    print("Using synthetic data; no dataset preparation needed.")
elif cache_is_complete(CACHE_DIR):
    print("Dataset cache found at", CACHE_DIR)
else:
    if RAW_ARCHIVE and not os.path.isdir(RAW_DATA_DIR):
        import shutil
        RAW_DATA_DIR = "/content/miniImageNet_raw"
        print("Extracting", RAW_ARCHIVE, "->", RAW_DATA_DIR)
        shutil.unpack_archive(RAW_ARCHIVE, RAW_DATA_DIR)
        inner = [os.path.join(RAW_DATA_DIR, d) for d in os.listdir(RAW_DATA_DIR)]
        if len(inner) == 1 and os.path.isdir(inner[0]):   # archive with a single top-level folder
            RAW_DATA_DIR = inner[0]
    build_cache(RAW_DATA_DIR, CACHE_DIR, image_size=84, num_workers=16)

if not USE_SYNTHETIC_DATA:
    for split in SPLITS:
        d = load_split(CACHE_DIR, split, mmap=True)
        validate_split_data(split, d)   # 64/16/20 classes, 600 images per class, 84x84x3 uint8
        print(f"{split}: {d.num_classes} classes x {IMAGES_PER_CLASS} images")
'''

ASSEMBLE_CELL = '''cfg = finalize_config(yaml.safe_load(CONFIG_YAML), smoke=QUICK_RUN)
cfg["paths"] = {"data_root": RAW_DATA_DIR, "cache_dir": CACHE_DIR,
                "results_dir": RESULTS_DIR, "checkpoint_dir": CHECKPOINT_DIR}
cfg["data"]["synthetic"] = USE_SYNTHETIC_DATA
cfg["experiment"]["seeds"] = list(SEEDS)

splits, MEAN, STD = load_data(cfg)
print({s: (d.num_classes, len(d.labels)) for s, d in splits.items()})
print("train way:", {s: train_way(cfg, s) for s in cfg["experiment"]["shots"]},
      "| test:", f"{cfg['eval']['n_way']}-way, {cfg['eval']['n_query']} queries, {cfg['eval']['n_episodes']} episodes")
print("normalisation mean/std:", np.round(MEAN, 4), np.round(STD, 4))
'''

SANITY_CELL = '''torch.manual_seed(0)
_s5, _q = torch.randn(25, 3, 84, 84), torch.randn(15, 3, 84, 84)
_s1 = _s5[::5]

# Embeddings are 1,600-dim
assert Conv4()(torch.randn(2, 3, 84, 84)).shape == (2, 1600)

# Zero-initialised attention gives the baseline's logits (identical backbone initialisation per seed)
_base = ProtoNet(init_seed=0).eval()
with torch.no_grad():
    _lb5, _ = _base(_s5, _q, 5, 5)
    _lb1, _ = _base(_s1, _q, 5, 1)
    for _flags in (dict(support_attn=True), dict(query_attn=True), dict(support_attn=True, query_attn=True)):
        _m = ProtoNet(init_seed=0, **_flags).eval()
        assert torch.allclose(_m(_s5, _q, 5, 5)[0], _lb5, rtol=1e-6, atol=1e-4), _flags
        assert torch.equal(_m(_s1, _q, 5, 1)[0], _lb1), _flags

# Support attention is an identity at K = 1, even with random (non-zero) weights
_sa = SupportAttention(1600)
torch.nn.init.normal_(_sa.fc2.weight)
_z = torch.randn(30, 1, 1600)
_p, _a = _sa(_z)
assert torch.equal(_p, _z[:, 0]) and torch.equal(_a, torch.ones(30, 1))

# Query attention works for N = 5 and N = 30, is class-permutation invariant and per-query independent
_qa = QueryAttention(1600)
with torch.no_grad():
    _qa.gamma.fill_(0.5)
for _n in (5, 30):
    _zq, _c = torch.randn(_n * 15, 1600), torch.randn(_n, 1600)
    _r, _att = _qa(_zq, _c)
    assert _r.shape == _zq.shape and _att.shape == (_n * 15, _n)
    _perm = torch.randperm(_n)
    assert torch.allclose(_qa(_zq, _c[_perm])[0], _r, atol=1e-4)
    assert torch.allclose(_qa(_zq[:3], _c)[0], _r[:3], atol=1e-4)

# Support and query sets are disjoint
_sampler = EpisodeSampler(splits["train"].labels, train_way(cfg, 5), 5, cfg["train"]["n_query"], seed=0)
for _ in range(10):
    _ep = _sampler.sample()
    assert not set(_ep.support.ravel()) & set(_ep.query.ravel())
    assert len(set(_ep.classes)) == _ep.support.shape[0]

print("All sanity checks passed. Parameter counts:")
for _name, _c in param_counts(cfg).items():
    print(f"  {_name:13s} {_c}")
'''

BASELINE_CELL = '''for shot in cfg["experiment"]["shots"]:
    for seed in cfg["experiment"]["seeds"]:
        run_single(cfg, "baseline", int(shot), int(seed), splits, MEAN, STD, DEVICE)
'''

BASELINE_COMPARE_CELL = '''print(f"{'shot':>4}  {'this run (mean ± 95% CI)':>26}  {'paper Table 2':>16}  {'difference':>10}")
for row in aggregate(cfg):
    if row["config"] != "baseline" or row["status"] != "done":
        continue
    ref_mean, ref_ci = PAPER_TABLE2[row["shot"]]
    print(f"{row['shot']:>4}  {format_pct(row['mean_acc'], row['ci95']):>26}  {format_pct(ref_mean, ref_ci):>16}  "
          f"{100 * (row['mean_acc'] - ref_mean):>+9.2f}pp")
if QUICK_RUN or USE_SYNTHETIC_DATA:
    print("(quick run / synthetic data: numbers are not comparable to the paper)")
'''

ATTN_CELL = '''for shot, name, seed in sorted(planned_runs(cfg), key=lambda r: (r[0], r[1], r[2])):
    if name == "baseline":
        continue
    run_single(cfg, name, shot, seed, splits, MEAN, STD, DEVICE)
for (shot, name), (target, note) in EQUIVALENT_RUNS.items():
    print(f"{shot}-shot {name}: {note}; not trained separately.")
'''

TABLE_CELL = '''from IPython.display import Markdown, display

rows = aggregate(cfg)
table_md = results_table_markdown(cfg, rows)
display(Markdown(table_md))

params = param_counts(cfg)
display(Markdown("| Configuration | Backbone | Support attention | Query attention | Total |\\n|---|---:|---:|---:|---:|\\n" +
                 "\\n".join(f"| {n} | {p['backbone']:,} | {p['support_attn']:,} | {p['query_attn']:,} | {p['total']:,} |"
                            for n, p in params.items())))
for r in rows:
    if r.get("paired"):
        p = r["paired"]
        print(f"{r['shot']}-shot {r['config']:12s} vs baseline: {format_pct(p['mean_diff'], p['ci95'], signed=True)} "
              f"(wins/ties/losses over episodes: {p['wins']}/{p['ties']}/{p['losses']})")
'''

PLOTS_CELL = '''import matplotlib.pyplot as plt

if any(r["status"] == "done" for r in rows):
    plot_accuracy(rows, PAPER_TABLE2, os.path.join(FIGURES_DIR, "accuracy.png"))
    plt.show()

def _have(name, shot, seed):
    return os.path.exists(result_path(cfg, name, shot, seed))

seed0 = cfg["experiment"]["seeds"][0]
full = "both" if 5 in cfg["experiment"]["shots"] else "query_attn"
viz_shot = 5 if full == "both" else 1
if _have("baseline", viz_shot, seed0) and _have(full, viz_shot, seed0):
    panels = {}
    for title, name in (("baseline", "baseline"), (f"{full} (full model)", full)):
        model = load_trained_model(cfg, name, viz_shot, seed0, DEVICE)
        panels[title] = compute_embeddings(model, splits["test"], MEAN, STD, DEVICE, n_classes=5, per_class=60)
    plot_tsne(panels, splits["test"].class_names, os.path.join(FIGURES_DIR, "tsne.png"))
    plt.show()

    test_eps = fixed_test_episodes(cfg, splits["test"], viz_shot)[:3]
    model = load_trained_model(cfg, full, viz_shot, seed0, DEVICE)
    aux = evaluate_episodes(model, splits["test"], test_eps, MEAN, STD, DEVICE, collect_aux=3)["aux"]
    if plot_support_weights(aux, os.path.join(FIGURES_DIR, "support_attention.png")) is not None:
        plt.show()
    if plot_query_attention(aux, os.path.join(FIGURES_DIR, "query_attention.png")) is not None:
        plt.show()
    print("learned query-attention gamma:", None if model.query_attn is None else float(model.query_attn.gamma.detach()))
else:
    print("Train the baseline and the full model first.")
'''

SAVE_CELL = '''import json

with open(os.path.join(RESULTS_DIR, "results_table.md"), "w", encoding="utf-8") as f:
    f.write(table_md + "\\n")
with open(os.path.join(RESULTS_DIR, "summary.json"), "w", encoding="utf-8") as f:
    json.dump(rows, f, indent=2)
print("Per-run results (summary + per-episode accuracies):", RESULTS_DIR)
print("Fixed test episodes:", os.path.join(RESULTS_DIR, "episodes"))
print("Checkpoints (best.pt per run):", CHECKPOINT_DIR)
print("Figures:", FIGURES_DIR)
print("Results table:", os.path.join(RESULTS_DIR, "results_table.md"))
print("To refresh the repository README, copy the results directory into the repo's results/ folder and run:")
print("  python scripts/run_ablation.py --report-only --update-readme")
'''

INTRO_MD = '''# Bidirectional Attention Prototypical Networks: miniImageNet study

A controlled study on miniImageNet (Ravi & Larochelle split). It reproduces vanilla **Prototypical Networks**
(Snell et al., NIPS 2017) and measures whether two lightweight, zero-initialised attention modules improve
5-way 1-shot and 5-shot accuracy under the identical protocol:

* **Support-side attention**: a learned softmax weighting of each class's support embeddings replaces the plain mean.
* **Query-side cross-attention**: each query attends over the episode's prototypes and is refined as `z + γ·context`.

Backbone, data, split, episode sampling, optimiser, schedule and the 600 test episodes are identical for every
configuration; only the attention flags differ. Both modules start as exact identities, so every model starts
training as the baseline.

This notebook is self-contained: all code is defined in its cells, generated from the project's source files.

**Contents**
1. Configuration
2. Environment
3. Google Drive
4. Data
5. Code
6. Sanity checks
7. Baseline (and comparison with the paper)
8. Attention configurations
9. Results table
10. Plots
11. Saved files

The notebook is resumable: a configuration whose result file already exists is skipped, and an interrupted
training run continues from its last validation checkpoint.'''


def build(config_overrides: dict | None = None) -> nbformat.NotebookNode:
    """Create the notebook object."""
    with open(os.path.join(ROOT, "configs", "default.yaml"), "r", encoding="utf-8") as f:
        yaml_text = f.read()
    cells = [
        new_markdown_cell(INTRO_MD),
        new_markdown_cell("## 1. Configuration"),
        new_code_cell(config_cell(yaml_text, config_overrides)),
        new_markdown_cell("## 2. Environment\nGPU check, missing packages, seeds."),
        new_code_cell(ENV_CELL),
        new_markdown_cell("## 3. Google Drive\nThe dataset cache, checkpoints and results live on Drive so they "
                          "survive disconnects."),
        new_code_cell(DRIVE_CELL),
        new_markdown_cell(DATA_MD),
    ]
    for rel, md in MODULE_CELLS["data"]:
        cells += [new_markdown_cell(md), new_code_cell(module_cell(rel))]
    cells += [new_markdown_cell("### Build or verify the cache"), new_code_cell(PREPARE_CELL),
              new_markdown_cell("## 5. Code\nEach cell below is one module of the project.")]
    for rel, md in MODULE_CELLS["code"]:
        cells += [new_markdown_cell(md), new_code_cell(module_cell(rel))]
    cells += [
        new_markdown_cell("### Assemble the configuration and load the data"),
        new_code_cell(ASSEMBLE_CELL),
        new_markdown_cell("## 6. Sanity checks\nPlain assertions on the model and the sampler."),
        new_code_cell(SANITY_CELL),
        new_markdown_cell("## 7. Baseline: vanilla ProtoNet\nTrained with 30-way episodes for 1-shot and 20-way "
                          "for 5-shot, tested 5-way on the fixed test episodes."),
        new_code_cell(BASELINE_CELL),
        new_markdown_cell("### Comparison with the paper (Table 2: 49.42 ± 0.78% 1-shot, 68.20 ± 0.66% 5-shot)"),
        new_code_cell(BASELINE_COMPARE_CELL),
        new_markdown_cell("## 8. Attention configurations\nSupport attention only (5-shot), query attention only, "
                          "and both (5-shot). At 1-shot support attention is an exact identity, so "
                          "`support_attn` equals the baseline and `both` equals `query_attn`; they are not "
                          "trained separately. All models are scored on the same fixed test episodes."),
        new_code_cell(ATTN_CELL),
        new_markdown_cell("## 9. Results\nMean ± 95% CI over the fixed test episodes, the paired difference to the "
                          "baseline over the same episodes, and parameter counts. Paper rows for context."),
        new_code_cell(TABLE_CELL),
        new_markdown_cell("## 10. Plots\nAccuracy with 95% CIs, t-SNE of test-class embeddings (baseline vs full "
                          "model), and the attention weights on a few test episodes."),
        new_code_cell(PLOTS_CELL),
        new_markdown_cell("## 11. Saved files"),
        new_code_cell(SAVE_CELL),
    ]
    for i, cell in enumerate(cells):
        cell["id"] = f"cell-{i:02d}"  # stable ids keep rebuilds byte-identical
    nb = new_notebook(cells=cells, metadata={
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
        "accelerator": "GPU",
        "colab": {"provenance": [], "gpuType": "T4"},
    })
    nbformat.validate(nb)
    code = "\n".join(c.source for c in nb.cells if c.cell_type == "code")
    if re.search(r"^\s*(from|import)\s+biattn_protonet", code, re.M):
        raise RuntimeError("generated notebook imports biattn_protonet")
    return nb


def execute_smoke(timeout: int = 1800) -> None:
    """Execute a CPU / synthetic-data / QUICK_RUN variant of the notebook end to end."""
    from nbclient import NotebookClient

    with tempfile.TemporaryDirectory() as tmp:
        work = os.path.join(tmp, "nb")
        nb = build({"QUICK_RUN": "True", "REQUIRE_GPU": "False", "USE_SYNTHETIC_DATA": "True",
                    "USE_DRIVE": "False", "LOCAL_DIR": repr(work.replace("\\", "/"))})
        os.makedirs(work, exist_ok=True)
        client = NotebookClient(nb, timeout=timeout, kernel_name="python3", resources={"metadata": {"path": tmp}})
        client.execute()
        out = os.path.join(ROOT, "runs", "notebook_smoke_executed.ipynb")
        os.makedirs(os.path.dirname(out), exist_ok=True)
        nbformat.write(nb, out)
        print("Smoke execution succeeded; executed copy:", out)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--check", action="store_true", help="exit 1 if train_colab.ipynb is out of date")
    p.add_argument("--execute-smoke", action="store_true", help="run a quick CPU/synthetic variant with nbclient")
    args = p.parse_args()
    nb = build()
    text = nbformat.writes(nb) + "\n"
    if args.check:
        with open(OUT, "r", encoding="utf-8") as f:
            current = f.read()
        if current != text:
            print("train_colab.ipynb is out of date; run python scripts/build_notebook.py")
            sys.exit(1)
        print("train_colab.ipynb is up to date.")
    else:
        with open(OUT, "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
        print("Wrote", OUT, f"({len(nb.cells)} cells)")
    if args.execute_smoke:
        execute_smoke()


if __name__ == "__main__":
    main()
