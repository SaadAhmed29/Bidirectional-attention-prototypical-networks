import os

import numpy as np
import torch

from biattn_protonet.data.miniimagenet import channel_stats
from biattn_protonet.experiment import (aggregate, planned_runs, result_path, results_table_markdown, run_single,
                                        update_readme)

CPU = torch.device("cpu")


def test_planned_runs_skip_equivalent_one_shot_configs(smoke_cfg):
    runs = planned_runs(smoke_cfg)
    assert (1, "support_attn", 0) not in runs and (1, "both", 0) not in runs
    assert (5, "support_attn", 0) in runs and (5, "both", 0) in runs and (1, "query_attn", 0) in runs


def test_end_to_end_smoke_runs_share_test_episodes(smoke_cfg, synthetic_splits, tmp_path):
    mean, std = channel_stats(synthetic_splits["train"].images)
    base = run_single(smoke_cfg, "baseline", 5, 0, synthetic_splits, mean, std, CPU, verbose=False)
    both = run_single(smoke_cfg, "both", 5, 0, synthetic_splits, mean, std, CPU, verbose=False)
    assert os.path.exists(result_path(smoke_cfg, "both", 5, 0))
    assert base["test_episodes_digest"] == both["test_episodes_digest"]
    assert len(both["per_episode_acc"]) == smoke_cfg["eval"]["n_episodes"]
    assert both["params"]["total"] == 420_418
    again = run_single(smoke_cfg, "both", 5, 0, synthetic_splits, mean, std, CPU, verbose=False)
    assert again["finished_at"] == both["finished_at"]  # resumed from the result file, not retrained

    smoke_cfg["experiment"]["shots"] = [5]
    rows = {r["config"]: r for r in aggregate(smoke_cfg)}
    assert rows["both"]["status"] == "done" and rows["query_attn"]["status"] == "pending"
    expected = np.mean(np.array(both["per_episode_acc"]) - np.array(base["per_episode_acc"]))
    assert np.isclose(rows["both"]["paired"]["mean_diff"], expected)

    table = results_table_markdown(smoke_cfg)
    assert "Paper, Table 2" in table and "68.20 ± 0.66%" in table and "*not run yet*" in table
    readme = tmp_path / "README.md"
    readme.write_text("intro\n<!-- RESULTS:START -->\nold\n<!-- RESULTS:END -->\nend\n", encoding="utf-8")
    update_readme(str(readme), table)
    text = readme.read_text(encoding="utf-8")
    assert "old" not in text and "68.20" in text and text.endswith("end\n")
