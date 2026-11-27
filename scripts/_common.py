"""Shared command-line plumbing for the scripts in this folder."""

import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
os.environ.setdefault("MPLBACKEND", "Agg")
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from biattn_protonet.utils.config import load_config  # noqa: E402


def base_parser(description: str) -> argparse.ArgumentParser:
    """Parser with --config, --smoke and --set options."""
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--config", default=os.path.join(ROOT, "configs", "default.yaml"), help="YAML config file")
    p.add_argument("--smoke", action="store_true",
                   help="tiny episodes and few steps on synthetic data (CPU check of the pipeline)")
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                   help="config overrides, e.g. --set train.max_episodes=1000 eval.n_episodes=600")
    p.add_argument("--cpu", action="store_true", help="force CPU even if CUDA is available")
    return p


def config_from_args(args: argparse.Namespace) -> dict:
    """Load the config and resolve relative paths against the repository root."""
    cfg = load_config(args.config, smoke=args.smoke, overrides=args.set)
    for key, value in cfg["paths"].items():
        if not os.path.isabs(value):
            cfg["paths"][key] = os.path.join(ROOT, value)
    return cfg
