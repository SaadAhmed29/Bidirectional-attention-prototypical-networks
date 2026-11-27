"""Re-evaluate a trained checkpoint on the fixed test episodes (or the validation split).

Results of the ablation are written by train.py / run_ablation.py; this script is for
inspecting a checkpoint without touching those files.

Example:
    python scripts/evaluate.py --model baseline --shot 5 --seed 0
"""

import numpy as np
from _common import base_parser, config_from_args

from biattn_protonet.data.miniimagenet import load_data
from biattn_protonet.data.sampler import generate_fixed_episodes
from biattn_protonet.engine.evaluator import evaluate_episodes, fixed_test_episodes, summarize
from biattn_protonet.experiment import load_trained_model
from biattn_protonet.models.protonet import parameter_breakdown
from biattn_protonet.utils.config import CONFIG_NAMES
from biattn_protonet.utils.seed import get_device
from biattn_protonet.utils.stats import format_pct


def main() -> None:
    p = base_parser(__doc__)
    p.add_argument("--model", choices=CONFIG_NAMES, required=True)
    p.add_argument("--shot", type=int, choices=[1, 5], required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--split", choices=["test", "val"], default="test")
    p.add_argument("--out", default=None, help="optional .npy path for per-episode accuracies")
    args = p.parse_args()
    cfg = config_from_args(args)
    device = get_device(not args.cpu)
    splits, mean, std = load_data(cfg)
    model = load_trained_model(cfg, args.model, args.shot, args.seed, device)
    if args.split == "test":
        episodes = fixed_test_episodes(cfg, splits["test"], args.shot)
    else:
        t = cfg["train"]
        episodes = generate_fixed_episodes(splits["val"].labels, cfg["eval"]["n_way"], args.shot,
                                           cfg["eval"]["n_query"], t["val_episodes"], t["val_episode_seed"])
    res = evaluate_episodes(model, splits[args.split], episodes, mean, std, device)
    s = summarize(res["acc"])
    print(f"{args.model} {args.shot}-shot seed {args.seed} on {args.split}: "
          f"{format_pct(s['mean_acc'], s['ci95'])} over {s['n_episodes']} episodes")
    print("parameters:", parameter_breakdown(model))
    if args.out:
        np.save(args.out, res["acc"])


if __name__ == "__main__":
    main()
