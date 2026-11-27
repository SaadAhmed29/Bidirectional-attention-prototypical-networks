"""Minimal metric logging to stdout and a JSON-lines file, plus JSON helpers."""

import json
import os
import time


class MetricLogger:
    """Append metric dictionaries to a JSONL file and echo a compact line to stdout."""

    def __init__(self, path: str | None = None, verbose: bool = True) -> None:
        self.path = path
        self.verbose = verbose
        self.start = time.time()
        if path:
            os.makedirs(os.path.dirname(path) or ".", exist_ok=True)

    def log(self, record: dict) -> None:
        """Write one record (a flat dict of scalars)."""
        record = {**record, "elapsed_s": round(time.time() - self.start, 1)}
        if self.path:
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(json.dumps(record) + "\n")
        if self.verbose:
            parts = [f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in record.items()]
            print(" ".join(parts), flush=True)


def save_json(obj, path: str) -> None:
    """Atomically write ``obj`` as pretty JSON, creating parent directories."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)
    os.replace(tmp, path)


def load_json(path: str):
    """Read a JSON file."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)
