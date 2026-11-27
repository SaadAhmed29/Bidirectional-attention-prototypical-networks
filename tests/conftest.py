import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from biattn_protonet.data.miniimagenet import make_synthetic_splits  # noqa: E402
from biattn_protonet.utils.config import load_config  # noqa: E402


@pytest.fixture(scope="session")
def synthetic_splits():
    return make_synthetic_splits(per_class=25)


@pytest.fixture()
def smoke_cfg(tmp_path):
    cfg = load_config(os.path.join(ROOT, "configs", "default.yaml"), smoke=True)
    cfg["paths"]["results_dir"] = str(tmp_path / "results")
    cfg["paths"]["checkpoint_dir"] = str(tmp_path / "checkpoints")
    cfg["train"]["max_episodes"] = 6
    cfg["train"]["val_every"] = 3
    cfg["train"]["log_every"] = 3
    cfg["eval"]["n_episodes"] = 4
    return cfg
