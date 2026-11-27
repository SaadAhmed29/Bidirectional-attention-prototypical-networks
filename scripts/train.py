"""Train and evaluate one configuration for one shot and one or more seeds.

Examples:
    python scripts/train.py --model baseline --shot 1
    python scripts/train.py --model both --shot 5 --seeds 0 1 2
    python scripts/train.py --model query_attn --shot 1 --smoke
"""

from _common import base_parser, config_from_args

from biattn_protonet.data.miniimagenet import load_data
from biattn_protonet.experiment import EQUIVALENT_RUNS, run_single
from biattn_protonet.utils.config import CONFIG_NAMES
from biattn_protonet.utils.seed import get_device


def main() -> None:
    p = base_parser(__doc__)
    p.add_argument("--model", choices=CONFIG_NAMES, required=True)
    p.add_argument("--shot", type=int, choices=[1, 5], required=True)
    p.add_argument("--seeds", type=int, nargs="+", default=None, help="default: experiment.seeds of the config")
    args = p.parse_args()
    cfg = config_from_args(args)
    if (args.shot, args.model) in EQUIVALENT_RUNS:
        target, note = EQUIVALENT_RUNS[(args.shot, args.model)]
        print(f"{args.model} at {args.shot}-shot is {note}; train '{target}' instead.")
        return
    device = get_device(not args.cpu)
    splits, mean, std = load_data(cfg)
    for seed in args.seeds or cfg["experiment"]["seeds"]:
        run_single(cfg, args.model, args.shot, seed, splits, mean, std, device)


if __name__ == "__main__":
    main()
