"""Re-evaluate frozen historical HARF architectures under a new validation protocol.

These architectures have already been selected in earlier experiments. Their
results are historical re-tuning comparisons, not a fresh blind model search.
No old HPO winner or evaluation metric is used to choose the initial parameters.
"""
from __future__ import annotations

import ast
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess

ML = Path(__file__).resolve().parents[1]
ROOTS = {
    "252ba364": ML / "runs/hpo_20261209_252ba364",
    "252ba364_slim": ML / "runs/hpo_20261211_252ba364_slim",
    "36e40d65": ML / "runs/20261211_185628_harf_fair_dual_150step/hpo",
}


def _assignments(source: str) -> dict:
    result = {}
    for stmt in ast.parse(source).body:
        if not isinstance(stmt, ast.Assign) or len(stmt.targets) != 1:
            continue
        target = stmt.targets[0]
        if isinstance(target, ast.Name):
            result[target.id] = (stmt, None, stmt.value)
        elif isinstance(target, ast.Tuple) and isinstance(stmt.value, ast.Tuple):
            for i, (name, value) in enumerate(zip(target.elts, stmt.value.elts, strict=True)):
                if isinstance(name, ast.Name):
                    result[name.id] = (stmt, i, value)
    return result


def _source(model: str) -> tuple[str, dict]:
    if model not in ROOTS:
        raise ValueError(f"Unknown historical model: {model}")
    root = ROOTS[model]
    source = (root / "source_solution.py").read_text()
    meta = json.loads((root / ("champion.json" if model == "36e40d65" else "node.json")).read_text())
    if hashlib.sha256(source.encode()).hexdigest() != meta["source_sha256"]:
        raise ValueError(f"Frozen historical source hash mismatch: {root}")
    return source, meta


def _contract(model: str) -> tuple[dict, dict]:
    source, _ = _source(model)
    assignments = _assignments(source)
    if "PARAMS" in assignments:
        return (ast.literal_eval(assignments["HPO_SPACE"][2]),
                ast.literal_eval(assignments["PARAMS"][2]))
    # Read the old tuner's literal specification without importing its mutable
    # module globals or allowing it to write into the old experiment folders.
    legacy = _assignments((ML / "hpo/tune_node.py").read_text())
    single = ast.literal_eval(legacy["SINGLE"][2])
    bands = ast.literal_eval(legacy["BANDS"][2])
    specs, values = {}, {}
    for name, (kind, limits, _) in single.items():
        if name not in assignments:
            continue
        values[name] = ast.literal_eval(assignments[name][2])
        specs[name] = {"kind": kind, **({"choices": list(limits)} if kind == "cat"
                                      else {"low": limits[0], "high": limits[1]})}
    for name, (low, width, _) in bands.items():
        if name not in assignments:
            continue
        lo, hi = ast.literal_eval(assignments[name][2])
        for suffix, limits, value in (("_LOW", low, lo), ("_WIDTH", width, round(hi - lo, 6))):
            specs[name + suffix] = {"kind": "float", "low": limits[0], "high": limits[1]}
            values[name + suffix] = value
    return specs, values


def space(model: str) -> dict:
    return _contract(model)[0]


def defaults(model: str) -> dict:
    return _contract(model)[1]


def provenance(model: str) -> dict:
    _, meta = _source(model)
    return {"source": str(ROOTS[model] / "source_solution.py"),
            "source_sha256": meta["source_sha256"], "historical_architecture": True,
            "selection_note": "Architecture selected in earlier experiments; historical re-tuning comparison"}


def render(model: str, params: dict) -> str:
    source, _ = _source(model)
    specs, default = _contract(model)
    if set(params) != set(default):
        raise ValueError("Parameters must exactly match the historical source contract")
    from engine.validation.hpo_contract import _value_problem, render_with_params
    for key, value in params.items():
        problem = _value_problem(value, specs[key])
        if problem:
            raise ValueError(f"{key}: {problem}")
    assignments = _assignments(source)
    if "PARAMS" in assignments:
        return render_with_params(source, params)
    constants = {key: value for key, value in params.items() if not key.endswith(("_LOW", "_WIDTH"))}
    for key, value in params.items():
        if key.endswith("_LOW"):
            name = key[:-4]
            constants[name] = (value, min(0.99, round(value + params[name + "_WIDTH"], 6)))
    changes = {}
    for key, value in constants.items():
        stmt, index, _ = assignments[key]
        changes.setdefault(stmt.lineno, (stmt, {}))[1][index] = value
    lines = source.splitlines(keepends=True)
    for _, (stmt, values) in sorted(changes.items(), reverse=True):
        target = ast.get_source_segment(source, stmt.targets[0])
        if None in values:
            value = repr(values[None])
        else:
            value = ", ".join(repr(values[i]) if i in values else ast.get_source_segment(source, item)
                              for i, item in enumerate(stmt.value.elts))
        lines[stmt.lineno - 1:stmt.end_lineno] = [f"{target} = {value}\n"]
    return "".join(lines)


def predict(model: str, params: dict, seed: int, split: Path, output: Path, gpu: int) -> Path:
    """Run one frozen architecture on exactly the supplied fold table, on one GPU.

    ``output`` is a dedicated trial directory. Failed runs can be retried; existing
    successful submissions are never silently accepted as results of new inputs.
    """
    if gpu < 0:
        raise ValueError("Historical HARF requires a nonnegative CUDA device index")
    split, output = Path(split).resolve(), Path(output).resolve()
    for name in ("df.csv", "fold_table.csv"):
        if not (split / name).is_file():
            raise FileNotFoundError(split / name)
    source = render(model, params)
    output.mkdir(parents=True, exist_ok=True)
    submission = output / "submission.csv"
    if submission.exists():
        raise FileExistsError(f"Refusing to overwrite a previous prediction: {submission}")
    (output / "solution.py").write_text(source)
    metadata = {**provenance(model), "params": params, "seed": seed, "split": str(split), "gpu": gpu,
                "input_sha256": {n: hashlib.sha256((split / n).read_bytes()).hexdigest()
                                 for n in ("df.csv", "fold_table.csv")}}
    (output / "prediction_manifest.json").write_text(json.dumps(metadata, indent=2))
    # ./input takes precedence over HARF_INPUT_DIR in the runtime: reject it.
    if (output / "input").exists():
        raise ValueError(f"Unexpected input override: {output / 'input'}")
    env = dict(os.environ, HARF_INPUT_DIR=str(split), HARF_OUT_SUBMISSION=str(submission),
               CUDA_VISIBLE_DEVICES=str(gpu), HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false",
               PYTHONPATH=str(ML), PYTHONHASHSEED=str(seed), OMP_NUM_THREADS="2", MKL_NUM_THREADS="2")
    with (output / "log.txt").open("w") as log:
        subprocess.run([str(ML / ".venv/bin/python"), "solution.py"], cwd=output,
                       env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    with (split / "fold_table.csv").open() as stream:
        folds = list(csv.DictReader(stream))
    from harf_runtime.constants import HORIZON, OIL_TARGETS
    expected = {(row["origin_dt"][:10], target, h) for row in folds
                for target in OIL_TARGETS for h in range(1, HORIZON + 1)}
    with submission.open() as stream:
        rows = list(csv.DictReader(stream))
    actual = {(row["origin_date"], row["target"], int(row["horizon"])) for row in rows}
    if len(rows) != len(expected) or actual != expected:
        raise ValueError("Historical prediction keys do not match supplied folds")
    if not all(math.isfinite(float(row["pred_price"])) and float(row["pred_price"]) > 0 for row in rows):
        raise ValueError("Historical predictions must be positive and finite")
    return submission
