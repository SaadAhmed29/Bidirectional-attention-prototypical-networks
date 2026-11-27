"""Run the full ablation (all shots x configurations x seeds), then write the report.

Finished runs are skipped, so the command can be restarted after an interruption.

Examples:
    python scripts/run_ablation.py                     # default: seed 0, both shots
    python scripts/run_ablation.py --seeds 0 1 2
    python scripts/run_ablation.py --report-only       # rebuild table/figures from result files
    python scripts/run_ablation.py --smoke             # CPU check on synthetic data
"""

import json
import os

from _common import ROOT, base_parser, config_from_args

from biattn_protonet.data.miniimagenet import load_data
from biattn_protonet.experiment import (PAPER_TABLE2, aggregate, param_counts, results_table_markdown,
                                        run_ablation, update_readme)
from biattn_protonet.utils.seed import get_device
from biattn_protonet.viz.plots import plot_accuracy


def main() -> None:
    p = base_parser(__doc__)
    p.add_argument("--seeds", type=int, nargs="+", default=None)
    p.add_argument("--report-only", action="store_true", help="skip training; only aggregate saved results")
    p.add_argument("--update-readme", action="store_true",
                   help="write the results table into README.md (ignored with --smoke)")
    args = p.parse_args()
    cfg = config_from_args(args)
    if args.seeds:
        cfg["experiment"]["seeds"] = args.seeds

    print("Parameter counts:", json.dumps(param_counts(cfg), indent=1))
    if not args.report_only:
        device = get_device(not args.cpu)
        splits, mean, std = load_data(cfg)
        run_ablation(cfg, splits, mean, std, device)

    rows = aggregate(cfg)
    table = results_table_markdown(cfg, rows)
    out_dir = cfg["paths"]["results_dir"]
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "results_table.md"), "w", encoding="utf-8") as f:
        f.write(table + "\n")
    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2)
    if any(r["status"] == "done" for r in rows):
        plot_accuracy(rows, PAPER_TABLE2, os.path.join(out_dir, "accuracy.png"))
    print(table)
    if args.update_readme and not cfg["smoke"]:
        update_readme(os.path.join(ROOT, "README.md"), table)
        print("README.md results table updated.")


if __name__ == "__main__":
    main()
