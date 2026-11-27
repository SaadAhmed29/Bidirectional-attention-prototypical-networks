import math
import os

import numpy as np
import pytest

from biattn_protonet.utils.config import config_for_run, load_config, model_flags, train_way
from biattn_protonet.utils.stats import format_pct, mean_ci95, paired_difference

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CFG = os.path.join(ROOT, "configs", "default.yaml")


def test_mean_ci95_formula():
    x = np.random.default_rng(0).uniform(size=600)
    mean, ci = mean_ci95(x)
    assert mean == pytest.approx(x.mean())
    assert ci == pytest.approx(1.96 * x.std(ddof=1) / math.sqrt(600))


def test_paired_difference():
    base = np.array([0.5, 0.6, 0.7, 0.8])
    model = base + np.array([0.1, 0.0, -0.1, 0.2])
    p = paired_difference(model, base)
    assert p["mean_diff"] == pytest.approx(0.05)
    assert (p["wins"], p["losses"], p["ties"]) == (2, 1, 1)
    with pytest.raises(ValueError):
        paired_difference(model[:3], base)
    assert format_pct(0.4942, 0.0078) == "49.42 ± 0.78%"


def test_default_config_matches_paper():
    cfg = load_config(CFG)
    assert train_way(cfg, 1) == 30 and train_way(cfg, 5) == 20
    t, e = cfg["train"], cfg["eval"]
    assert (t["n_query"], t["lr"], t["lr_step"], t["lr_gamma"], t["weight_decay"]) == (15, 1e-3, 2000, 0.5, 0.0)
    assert (e["n_way"], e["n_query"], e["n_episodes"]) == (5, 15, 600)
    assert cfg["model"]["support_attn"] is False and cfg["model"]["query_attn"] is False


def test_overrides_and_flags():
    cfg = load_config(CFG, overrides=["train.max_episodes=7", "train.way.1=10", "model.query_dim=32"])
    assert cfg["train"]["max_episodes"] == 7 and train_way(cfg, 1) == 10 and cfg["model"]["query_dim"] == 32
    assert model_flags("both") == {"support_attn": True, "query_attn": True}
    assert model_flags("baseline") == {"support_attn": False, "query_attn": False}
    run = config_for_run(cfg, "support_attn", 5, 2)
    assert run["model"]["support_attn"] and not run["model"]["query_attn"] and run["seed"] == 2
    assert cfg["model"]["support_attn"] is False  # original untouched
    smoke = load_config(CFG, smoke=True)
    assert smoke["data"]["synthetic"] and smoke["smoke"]
