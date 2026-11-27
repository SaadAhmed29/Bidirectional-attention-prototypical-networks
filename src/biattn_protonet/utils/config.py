"""Configuration loading: YAML file, smoke overrides and dotted CLI overrides."""

import copy
from typing import Any

import yaml

CONFIG_NAMES = ("baseline", "support_attn", "query_attn", "both")


def deep_update(base: dict, override: dict) -> dict:
    """Recursively merge ``override`` into a copy of ``base``."""
    out = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_update(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def set_dotted(cfg: dict, dotted_key: str, value: Any) -> None:
    """Set ``cfg['a']['b']`` from ``'a.b'``; digit keys address existing integer keys."""
    keys = dotted_key.split(".")
    node = cfg
    for k in keys[:-1]:
        key: Any = int(k) if k.isdigit() and int(k) in node else k
        node = node.setdefault(key, {})
    last: Any = keys[-1]
    if last.isdigit() and (int(last) in node or not node or all(isinstance(x, int) for x in node)):
        last = int(last)
    node[last] = value


def parse_overrides(items: list[str] | None) -> list[tuple[str, Any]]:
    """Parse ``key=value`` strings; values are interpreted as YAML scalars or lists."""
    parsed = []
    for item in items or []:
        if "=" not in item:
            raise ValueError(f"Override must look like key=value, got {item!r}")
        key, raw = item.split("=", 1)
        parsed.append((key.strip(), yaml.safe_load(raw)))
    return parsed


def finalize_config(cfg: dict, smoke: bool = False, overrides: list[tuple[str, Any]] | None = None) -> dict:
    """Apply the ``smoke`` block (if requested) and explicit overrides to a config dict."""
    smoke_block = cfg.get("smoke", {}) or {}
    out = {k: v for k, v in cfg.items() if k != "smoke"}
    if smoke:
        out = deep_update(out, smoke_block)
    out = copy.deepcopy(out)
    for key, value in overrides or []:
        set_dotted(out, key, value)
    out["smoke"] = bool(smoke)
    return out


def load_config(path: str, smoke: bool = False, overrides: list[str] | None = None) -> dict:
    """Load the YAML config, apply the smoke block if requested, then CLI overrides."""
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    return finalize_config(cfg, smoke=smoke, overrides=parse_overrides(overrides))


def model_flags(config_name: str) -> dict:
    """Map an ablation configuration name to the two attention flags."""
    if config_name not in CONFIG_NAMES:
        raise ValueError(f"Unknown configuration {config_name!r}; expected one of {CONFIG_NAMES}")
    return {
        "support_attn": config_name in ("support_attn", "both"),
        "query_attn": config_name in ("query_attn", "both"),
    }


def config_for_run(cfg: dict, config_name: str, shot: int, seed: int) -> dict:
    """Return a copy of ``cfg`` specialised to one (configuration, shot, seed) run."""
    run = copy.deepcopy(cfg)
    run["model"].update(model_flags(config_name))
    run["train"]["shot"] = int(shot)
    run["seed"] = int(seed)
    run["config_name"] = config_name
    return run


def train_way(cfg: dict, shot: int) -> int:
    """Training way for a shot (30-way for 1-shot, 20-way for 5-shot by default)."""
    ways = cfg["train"]["way"]
    return int(ways[shot] if shot in ways else ways[str(shot)])
