"""The seed's own validation metrics: the baseline of every later node, kept in logs/baseline_val52.json."""

from __future__ import annotations

import json
import os
from numbers import Integral, Real
from pathlib import Path

FILE = "baseline_val52.json"


def save(log_dir: Path | str, node_id: str, metrics: dict,
         submission_path: Path | str | None = None) -> dict[str, float]:
    """Write the scalar metrics; returns them."""
    scalars = {k: int(v) if isinstance(v, Integral) else float(v) for k, v in metrics.items()
               if isinstance(v, Real) and not isinstance(v, bool)}
    data = {"node_id": str(node_id), "metrics": scalars}
    if submission_path is not None:
        data["submission_path"] = str(submission_path)
    path = Path(log_dir) / FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    os.replace(tmp, path)
    return scalars


def _load(log_dir: Path | str) -> dict | None:
    path = Path(log_dir) / FILE
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def load(log_dir: Path | str) -> tuple[str, dict[str, float]] | None:
    """(seed node id, metrics), or None when the seed has not run yet."""
    data = _load(log_dir)
    return None if data is None else (data["node_id"], data["metrics"])


def load_submission_path(log_dir: Path | str) -> Path | None:
    """Return the stored path when the seed's submission is still available."""
    data = _load(log_dir)
    if data and data.get("submission_path"):
        path = Path(data["submission_path"])
        if path.is_file():
            return path
    return None
