# Bidirectional Attention Prototypical Networks

A controlled study on miniImageNet. We reproduce vanilla Prototypical Networks (Snell, Swersky & Zemel,
NIPS 2017) with the paper's own protocol. We then add two lightweight attention modules: one on the
support side, which shapes how prototypes are formed, and one on the query side, which refines each query
against the episode's prototypes. We measure whether they change 5-way 1-shot and 5-shot accuracy. The
attention modules are the only difference between compared models. Backbone, data split, episode sampling,
optimiser, learning-rate schedule, early stopping and the 600 test episodes are identical. Both modules are
initialised as exact identities, so every model starts training as the baseline.

## Method

**Baseline (paper Eq. 1-2).** A Conv4 encoder (4 × [Conv 3×3, 64 → BatchNorm → ReLU → MaxPool 2×2]) maps an
84×84 image to a 1,600-dim embedding. The prototype of class k is the mean of its embedded support points,
`c_k = (1/|S_k|) Σ f(x_i)`. Logits are negative squared Euclidean distances, `-‖f(x) − c_k‖²`, and the loss is
the negative log-likelihood of the true class. Algorithm 1 in the paper normalises the prototype by `1/N_C`,
which is a typo; we use `1/|S_k|` as in Eq. 1.

**Support-side attention (prototype formation).** For the K support embeddings of one class:

```
s_i   = w2ᵀ ReLU(W1 z_i + b1) + b2          (hidden size 64)
α     = softmax(s / τ)  over the K samples   (τ = 1)
c_k   = Σ_i α_i z_i
```

`w2` and `b2` are initialised to zero, so α is uniform and `c_k` equals the plain mean at the start. With K = 1
the softmax has a single element, so the module is an exact identity at 1-shot. It is therefore not trained
separately at 1-shot (see the results table).

**Query-side cross-attention (query refinement).** Each query attends over the N prototypes of its episode:

```
q = W_q z,  k_j = W_k c_j            (projections to d = 64, no bias)
a_j = softmax_j(q · k_j / √d)
context = Σ_j a_j c_j                (values are the raw prototypes)
z' = z + γ · context                 (γ learnable, initialised to 0)
```

Distances are then computed between `z'` and the prototypes, which are plain or support-attended. Each query
is processed independently and attends only to prototypes, never to other queries, so a prediction cannot
depend on the rest of the query set. There are no positional encodings and no parameters tied to N. The module
therefore works for 30-way training and 5-way testing, and it is invariant to class order. With `heads > 1`,
the d dimensions are split into heads and their attention distributions are averaged.

**Why zero initialisation.** At step 0, every attention configuration computes exactly the baseline's
function from exactly the baseline's backbone weights. Any accuracy difference after training therefore comes
from what the modules learn, not from a different starting point. The tests check this property.

**Configurations** (selected by `model.support_attn` / `model.query_attn`, all sharing one code path):

| Name | Support attention | Query attention | Trainable parameters |
|---|---|---|---:|
| `baseline` | – | – | 113,088 |
| `support_attn` | ✓ | – | 215,617 (+102,529) |
| `query_attn` | – | ✓ | 317,889 (+204,801) |
| `both` | ✓ | ✓ | 420,418 |

A full `nn.MultiheadAttention` on 1,600 dims would add about 10M parameters. These modules add 0.1-0.3M.
That is small in absolute terms but comparable to the 113K backbone (see Limitations).

## Repository layout

```
configs/default.yaml           single config driving everything (CLI overrides with --set key=value)
src/biattn_protonet/
  data/miniimagenet.py         pinned split, verification, uint8 cache, synthetic data
  data/sampler.py              episodic sampler, fixed evaluation episodes
  models/backbone.py           Conv4
  models/support_attention.py  support-side attention
  models/query_attention.py    query-side cross-attention
  models/protonet.py           ProtoNet with both modules behind flags
  engine/trainer.py            Adam, step LR, validation, early stopping, resumable checkpoints
  engine/evaluator.py          fixed-episode evaluation, CI
  experiment.py                ablation runner, aggregation, paired statistics, results table
  utils/                       config, seeding, statistics, logging
  viz/plots.py                 accuracy, t-SNE and attention figures
scripts/                       prepare_data, train, evaluate, run_ablation, build_notebook
tests/                         pytest suite (synthetic data, CPU)
train_colab.ipynb              standalone Colab notebook (generated)
```

## Setup

```bash
pip install -r requirements.txt     # or: pip install -e .  (package only)
python -m pytest                    # about 40 tests on synthetic data, CPU, under a minute
```

## Dataset

The study uses the **Ravi & Larochelle (ICLR 2017) split** of miniImageNet: 100 classes with 600 images each,
divided into 64 train, 16 validation and 20 test classes, at 84×84. The split CSVs (`filename,label`) are the
ones published with the Meta-Learner LSTM code in `twitter/meta-learning-lstm`, under
`data/miniImagenet/{train,val,test}.csv`. `scripts/prepare_data.py` downloads them from
`https://raw.githubusercontent.com/twitter/meta-learning-lstm/master/data/miniImagenet/<split>.csv`. It checks
them against SHA-256 hashes and class lists pinned in `src/biattn_protonet/data/miniimagenet.py`, and requires
64/16/20 disjoint classes with exactly 600 images each. No other split is accepted.

The images themselves are not redistributed here. The Meta-Learner LSTM README asks users to download the
corresponding ImageNet images into an `images/` folder; miniImageNet images derive from ILSVRC-2012 and fall
under the ImageNet terms of use. Obtain the image folder yourself, then place it in one of these layouts:

```
data/miniImageNet/images/n0153282900000005.jpg ...   # flat, named exactly as in the CSVs (exact image match)
data/miniImageNet/{train,val,test}/<wnid>/*.jpg       # or one folder per class with exactly 600 images
```

With per-class folders, classes are matched by WordNet id and images are taken in sorted order. Images
other than 84×84 are resized with Lanczos filtering. Then build the cache once (about 1.3 GB of uint8 arrays):

```bash
python scripts/prepare_data.py --set paths.data_root=data/miniImageNet paths.cache_dir=data/cache
```

## Running

```bash
# one configuration (results go to results/<shot>shot/<config>/seed<k>/result.json)
python scripts/train.py --model baseline --shot 1
python scripts/train.py --model both --shot 5 --seeds 0 1 2

# the full ablation: baselines first, finished runs skipped, so it can be restarted at any time
python scripts/run_ablation.py                  # seed 0
python scripts/run_ablation.py --seeds 0 1 2

# rebuild the table and figure from saved result files and refresh this README
python scripts/run_ablation.py --report-only --update-readme

# inspect a checkpoint (does not touch result files)
python scripts/evaluate.py --model query_attn --shot 1 --seed 0

# CPU check of the whole pipeline on synthetic data (tiny episodes, few steps; writes to runs/smoke/)
python scripts/run_ablation.py --smoke
```

Any config value can be overridden, e.g. `--set train.patience=20 model.query_dim=32`. Hyperparameters of
the attention modules must be chosen on the validation classes only. The test episodes are used only for
the final evaluation.

## Colab notebook

`train_colab.ipynb` is a **standalone** notebook. Download that one file, open it in Google Colab with a GPU
runtime and run it top to bottom. It needs no clone, no package install and no imports from this repository.
Its code cells are generated from `src/biattn_protonet/` by `scripts/build_notebook.py`, and its configuration
cell embeds `configs/default.yaml`, so the repository remains the single source of truth. After changing any
source file or the config:

```bash
python scripts/build_notebook.py                  # regenerate train_colab.ipynb
python scripts/build_notebook.py --check          # verify it is current (also covered by the tests)
python scripts/build_notebook.py --execute-smoke  # run a CPU / synthetic / QUICK_RUN copy end to end
```

The notebook keeps the dataset cache, checkpoints and results on Google Drive. It is resumable: finished
configurations are skipped and interrupted training continues from the last validation checkpoint.
`QUICK_RUN = True` shrinks episodes and steps so the pipeline can be checked in minutes; quick runs write to a
separate folder. To publish results in this README, copy the notebook's `results/` folder into the repository
and run `python scripts/run_ablation.py --report-only --update-readme`.

## Protocol (from the paper)

| | Setting |
|---|---|
| Split | Ravi & Larochelle, 64 / 16 / 20 classes, 600 images each, 84×84 |
| Backbone | Conv4, 64 filters, 1,600-dim output, shared by support and query |
| Distance | squared Euclidean |
| Training episodes | 30-way 1-shot, 20-way 5-shot, 15 queries per class; train shot = test shot |
| Optimiser | Adam, lr 1e-3, halved every 2,000 episodes, no regularisation except BN, no augmentation |
| Stopping | early stopping on validation loss (validation classes only) |
| Test | 5-way, 15 queries per class, 600 episodes, mean ± 1.96·std/√600 |

## Implementation details not specified in the paper

| Item | Choice (config key) |
|---|---|
| Input normalisation | pixels scaled to [0, 1], then standardised with the per-channel mean/std of the 64 training classes, computed once when the cache is built (`data.normalize`) |
| Resizing | Lanczos to 84×84, only for images that are not already 84×84 |
| Validation episodes | 600 fixed episodes on the 16 validation classes, in the test setting (5-way, same shot, 15 queries), seed 4321 (`train.val_episodes`, `train.val_episode_seed`) |
| Validation frequency | every 500 training episodes (`train.val_every`) |
| Early stopping | on mean validation loss, patience 10 validations, i.e. 5,000 episodes (`train.early_stop_metric`, `train.patience`) |
| Maximum episodes | 30,000 (`train.max_episodes`); by then the learning rate is 1e-3 · 0.5¹⁵ ≈ 3e-8 |
| Checkpoint selection | best validation loss; the test set is never used for selection |
| LR schedule | `StepLR(step_size=2000, gamma=0.5)`, stepped once per episode |
| BatchNorm | training: batch statistics over the support and query images of the episode (one forward pass); validation/test: `model.eval()` running statistics (PyTorch default momentum 0.1) |
| Conv details | 3×3, padding 1, conv bias kept, PyTorch default initialisation |
| Confidence interval | 1.96 · sample std (ddof = 1) / √n over episodes |
| Test episodes | generated once from seed 1234 and saved to `results/episodes/`; every model and seed is scored on the same list (verified with a hash stored in each result file) |
| Seeds | for a given seed, every configuration gets the same backbone initialisation and the same sequence of training episodes; attention modules are initialised from separate seeds |
| Multiple seeds | per-episode accuracies are averaged over seeds before the CI over episodes is computed; per-seed means are also stored |
| Paired comparison | per-episode difference (model − baseline) on the same episodes, mean ± 1.96·std/√n, plus win/tie/loss counts |
| Attention module choices | support scorer hidden size 64, τ = 1; query projections d = 64 without bias, one head, values = raw prototypes (`model.*`) |

## Results

The table below is generated from the result files in `results/` by
`python scripts/run_ablation.py --report-only --update-readme`. Rows marked *not run yet* are placeholders
until the training runs exist. The paper rows are the numbers reported in Snell et al. (2017), Table 2.

<!-- RESULTS:START -->
| Shot | Configuration | Params | Train way | Seeds | 5-way test accuracy (95% CI) | Paired Δ vs baseline (95% CI) |
|---|---|---:|---:|---|---|---|
| 1 | Paper, Table 2 (ProtoNet) | – | 30 | – | 49.42 ± 0.78% | – |
| 1 | baseline | 113,088 | 30 | – | *not run yet* | – |
| 1 | support_attn | 215,617 | 30 | – | *same as baseline (support attention is an identity at 1-shot)* | – |
| 1 | query_attn | 317,889 | 30 | – | *not run yet* | – |
| 1 | both | 420,418 | 30 | – | *same as query_attn (support attention is an identity at 1-shot)* | – |
| 5 | Paper, Table 2 (ProtoNet) | – | 20 | – | 68.20 ± 0.66% | – |
| 5 | baseline | 113,088 | 20 | – | *not run yet* | – |
| 5 | support_attn | 215,617 | 20 | – | *not run yet* | – |
| 5 | query_attn | 317,889 | 20 | – | *not run yet* | – |
| 5 | both | 420,418 | 20 | – | *not run yet* | – |

Test: 5-way, 15 queries per class, 600 fixed episodes shared by all models (seed 1234). With several seeds, per-episode accuracies are averaged over seeds before computing the CI.
<!-- RESULTS:END -->

## Limitations

* **Support attention is a no-op at 1-shot.** With one support example per class, the softmax over a single
  element is 1. At 1-shot, `support_attn` is identical to `baseline` and `both` is identical to `query_attn`;
  the table marks those cells and they are not trained.
* **A null or mixed result is a valid outcome.** The baseline is strong for its size, and the attention modules
  start as the baseline. If the paired differences are within their confidence intervals, the right
  conclusion is "no measurable effect under this protocol".
* **Parameter count.** The modules are small next to a full multi-head attention layer, but the query
  projections (about 205K parameters) are larger than the 113K backbone. A gain could therefore partly come
  from extra capacity rather than from the attention mechanism itself.
* **What the confidence intervals cover.** The paired CI over test episodes reflects test-episode sampling
  only. Variance across training seeds is visible only when several seeds are run (`--seeds 0 1 2`); with the
  default single seed, differences smaller than typical seed-to-seed variation should not be over-interpreted.
* **Reproduction gap.** Small differences from the paper's numbers can come from the unspecified details listed
  above (normalisation, validation schedule, patience) and from non-deterministic cuDNN kernels
  (`train.deterministic: true` trades speed for determinism).
* **Hyperparameters of the modules** (hidden size, d, τ, heads) are set to defaults, not tuned. Any tuning must
  use the validation classes only.

## Reference

Jake Snell, Kevin Swersky, Richard Zemel. *Prototypical Networks for Few-shot Learning.* NIPS 2017.
Sachin Ravi, Hugo Larochelle. *Optimization as a Model for Few-shot Learning.* ICLR 2017 (data split).
