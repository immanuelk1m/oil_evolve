"""Tune one evolve node's constants on pre-2023 validation origins only, then evaluate once on the 168 evaluation
origins: the same steps and rules as hpo/tune_solution.py (which stays as the ce95e3ef record), for the node family
whose constants are tuple-unpacked (`POOL_SIZE, ACTIVE_K, COVARIATE_COUNT = 32, 3, 24`) or bands (`X = (lo, hi)`).

    HPO_NODE=<first 8 hex of the node id, or a named id like 0f195409_prone> python hpo/tune_node.py <setup|check|space|tune|best|final|report>

Runs from all node pipelines share one pool of slot tokens (runs/hpo_nodes_locks): token k pins a run to cores
4+2k..5+2k and to GPU k % 2. The number of tokens is read from runs/hpo_nodes_locks/tokens at every acquisition.
"""

from __future__ import annotations

import ast
import fcntl
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

NODE = os.environ["HPO_NODE"]
assert re.fullmatch(r"[0-9a-f]{8}(_[a-z0-9]+)?", NODE), f"HPO_NODE must be 8 hex chars or a named node id: {NODE!r}"

ML = Path(__file__).resolve().parents[1]
os.environ["HPO_ROOT"] = str(ML / f"runs/hpo_20261209_{NODE}")
import tune_solution as ts  # noqa: E402  (reads HPO_ROOT at import)

ROOT = ts.ROOT
LOCKS = ML / "runs" / "hpo_nodes_locks"
MAX_TOKENS, CORE_FIRST, CORES_PER_TOKEN, N_GPU = 10, 4, 2, 2

# constant -> (kind, spec, probe). A band constant `X = (lo, hi)` is searched as X_LOW and X_WIDTH (hi = lo + width).
SINGLE = {
    "ACTIVE_K": ("int", (1, 10), 5),
    "POOL_SIZE": ("cat", (16, 24, 32, 48), 16),
    "COVARIATE_COUNT": ("cat", (8, 12, 16, 24, 32), 12),
    "POINT_DECAY": ("float", (0.85, 1.0), 0.88),
    "SHOCK_COOLDOWN": ("cat", (2, 4, 6), 2),
    "PATH_RERANK_MIN_VOL": ("float", (0.5, 0.9), 0.55),
    "DELTA_CLIP": ("cat", (3.0, 6.0, 9.0), 3.0),
    "CONSENSUS_PRIOR": ("logfloat", (0.05, 1.0), 1.0),
    "GULF_ONSET_PCT": ("float", (0.80, 0.97), 0.82),
}
BANDS = {  # name -> ((low range), (width range), (probe low, probe width))
    "RETRIEVAL_STRESS_BAND": ((0.5, 0.8), (0.05, 0.25), (0.55, 0.2)),
    "PROJECTION_STRESS_BAND": ((0.7, 0.9), (0.04, 0.2), (0.75, 0.18)),
    "VOL_EXCESS_BAND": ((0.4, 0.7), (0.1, 0.4), (0.42, 0.15)),
    "VOL_MATCH_BAND": ((0.3, 0.6), (0.1, 0.4), (0.32, 0.15)),
}
BAND_HIGH_MAX = 0.99


# --------------------------------------------------------------------------- node source

def _find_node() -> dict:
    """The node's id, code and metric from the newest journal that holds it (exactly one id may match)."""
    journals = sorted(ML.glob("runs/*/logs/journal.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    for path in journals:
        for attempt in range(5):  # a live run may be rewriting the file
            try:
                nodes = json.loads(path.read_text())["nodes"]
                break
            except json.JSONDecodeError:
                time.sleep(2)
        else:
            raise RuntimeError(f"{path}: unreadable journal")
        # a named node (0f195409_prone) matches only its full id; 0f195409 does not match it
        hits = [n for n in nodes if n["id"] == NODE or ("_" not in n["id"] and n["id"].startswith(NODE))]
        if len({n["id"] for n in hits}) > 1:
            raise RuntimeError(f"{NODE}: several node ids match in {path}")
        if hits:
            n = hits[0]
            if n.get("is_buggy") or n["metric"]["value"] is None:
                raise RuntimeError(f"{n['id']}: buggy node or no metric")
            return dict(id=n["id"], step=n.get("step"), metric=float(n["metric"]["value"]), journal=str(path),
                        pred_hash=n.get("pred_hash"), code_hash=n.get("code_hash"), code=n["code"])
    raise RuntimeError(f"{NODE}: not in any journal")


def _node() -> dict:
    meta = ROOT / "node.json"
    if meta.exists():
        info = json.loads(meta.read_text())
        assert ts._sha(ROOT / "source_solution.py") == info["source_sha256"], "source_solution.py changed"
        return info
    ROOT.mkdir(parents=True, exist_ok=True)
    n = _find_node()
    (ROOT / "source_solution.py").write_text(n.pop("code"))
    n["source_sha256"] = ts._sha(ROOT / "source_solution.py")
    meta.write_text(json.dumps(n, indent=1))
    return n


# --------------------------------------------------------------------------- constants in the source

def _assignments(src: str) -> dict:
    """Module-level constant name -> (statement, element index or None)."""
    out: dict = {}
    for stmt in ast.parse(src).body:
        if not (isinstance(stmt, ast.Assign) and len(stmt.targets) == 1):
            continue
        tgt = stmt.targets[0]
        if isinstance(tgt, ast.Name):
            pairs = [(tgt.id, None)]
        elif isinstance(tgt, ast.Tuple) and all(isinstance(e, ast.Name) for e in tgt.elts):
            literal = isinstance(stmt.value, ast.Tuple) and len(stmt.value.elts) == len(tgt.elts)
            # unpacking a non-tuple value (`A, B = OIL_TARGETS`) cannot be rewritten: index -1 marks it
            pairs = [(e.id, i if literal else -1) for i, e in enumerate(tgt.elts)]
        else:
            continue
        for name, i in pairs:
            if name in out:
                raise RuntimeError(f"{name}: assigned more than once at module level")
            out[name] = (stmt, i)
    return out


def _value(src: str, name: str):
    stmt, i = _assignments(src)[name]
    if i == -1:
        raise RuntimeError(f"{name}: assigned by unpacking a non-literal, cannot be searched")
    return ast.literal_eval(stmt.value if i is None else stmt.value.elts[i])


def build_space(src: str) -> tuple[dict, dict, dict]:
    """(space, default, probe) for the constants this source defines; defaults come from the source."""
    have = _assignments(src)
    space, default, probe = {}, {}, {}
    for name, (kind, spec, pr) in SINGLE.items():
        if name not in have:
            continue
        v = _value(src, name)
        if kind == "cat":
            assert v in spec, f"{name}: default {v!r} not among {spec}"
        else:
            assert spec[0] <= v <= spec[1], f"{name}: default {v!r} outside {spec}"
        assert pr != v, f"{name}: probe equals default"
        space[name], default[name], probe[name] = (kind, spec, v), v, pr
    for name, (low_rng, width_rng, (plo, pw)) in BANDS.items():
        if name not in have:
            continue
        lo, hi = _value(src, name)
        w = round(hi - lo, 6)
        assert low_rng[0] <= lo <= low_rng[1] and width_rng[0] <= w <= width_rng[1], f"{name}: default ({lo}, {hi})"
        for suffix, rng, v, p in (("_LOW", low_rng, lo, plo), ("_WIDTH", width_rng, w, pw)):
            assert p != v, f"{name}{suffix}: probe equals default"
            space[name + suffix], default[name + suffix], probe[name + suffix] = ("float", rng, v), v, p
    return space, default, probe


def constants(params: dict) -> dict:
    """Search parameters -> module constants (band LOW/WIDTH pairs become the (lo, hi) tuple)."""
    c = {k: v for k, v in params.items() if not k.endswith(("_LOW", "_WIDTH"))}
    for name in BANDS:
        if name + "_LOW" in params:
            lo = params[name + "_LOW"]
            c[name] = (lo, min(BAND_HIGH_MAX, round(lo + params[name + "_WIDTH"], 6)))
    return c


def render(params: dict) -> str:
    """Source text with each searched constant's module-level assignment statement rewritten."""
    src = (ROOT / "source_solution.py").read_text()
    have = _assignments(src)
    new = constants(params)
    stmts: dict = {}
    for name, value in new.items():
        stmt, i = have[name]
        stmts.setdefault(id(stmt), (stmt, {}))[1][i] = value
    lines = src.splitlines(keepends=True)
    for stmt, changes in sorted(stmts.values(), key=lambda s: -s[0].lineno):
        tgt = ast.get_source_segment(src, stmt.targets[0])
        if None in changes:
            text = f"{tgt} = {changes[None]!r}\n"
        else:
            vals = [repr(changes[i]) if i in changes else ast.get_source_segment(src, e)
                    for i, e in enumerate(stmt.value.elts)]
            text = f"{tgt} = {', '.join(vals)}\n"
        lines[stmt.lineno - 1:stmt.end_lineno] = [text]
    return "".join(lines)


# --------------------------------------------------------------------------- shared slot tokens

def _tokens() -> int:
    n = int((LOCKS / "tokens").read_text().strip())
    assert 1 <= n <= MAX_TOKENS, n
    return n


class _Token:
    def __enter__(self):
        LOCKS.mkdir(parents=True, exist_ok=True)
        while True:
            for k in range(_tokens()):
                f = open(LOCKS / f"slot_{k}", "w")
                try:
                    fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    f.close()
                    continue
                self.k, self.f = k, f
                return self
            time.sleep(3)

    def __exit__(self, *exc):
        fcntl.flock(self.f, fcntl.LOCK_UN)
        self.f.close()


def launch(group: str, name: str, params: dict, folds: str, data: str, slot: int = 0) -> dict | None:
    """tune_solution.launch with the cores and GPU taken from a shared token instead of the pipeline slot."""
    d = ROOT / group / name
    if (d / "result.json").exists():
        return json.loads((d / "result.json").read_text())
    if d.exists():
        shutil.rmtree(d)
    (d / "input").mkdir(parents=True)
    (d / "solution.py").write_text(render(params))
    (d / "params.json").write_text(json.dumps(params, indent=1))
    (d / "input" / "df.csv").symlink_to(ROOT / "data" / "df_until_2023-01-02.csv" if data == "cut"
                                        else (ts.DATA / "df.csv").resolve())
    fold_src = (ts.DATA / "fold_table.csv").resolve() if folds == "eval" else ROOT / "data" / f"fold_{folds}.csv"
    (d / "input" / "fold_table.csv").symlink_to(fold_src)
    script = "solution.py" if folds == "eval" else "wrapper.py"
    if folds != "eval":
        (d / "wrapper.py").write_text(ts.WRAPPER)
    with _Token() as tok:
        first = CORE_FIRST + tok.k * CORES_PER_TOKEN
        env = dict(os.environ, HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false",
                   HARF_OUT_SUBMISSION=str(d / "submission.csv"), CUDA_VISIBLE_DEVICES=str(tok.k % N_GPU))
        cmd = ["taskset", "-c", f"{first}-{first + CORES_PER_TOKEN - 1}", str(ts.PY), script]
        (d / "token.txt").write_text(f"token {tok.k} cores {first}-{first + CORES_PER_TOKEN - 1} gpu {tok.k % N_GPU}\n")
        t0 = time.time()
        with open(d / "log.txt", "w") as log:
            rc = subprocess.run(cmd, cwd=d, env=env, stdout=log, stderr=subprocess.STDOUT).returncode
    if rc != 0:
        ts._log(f"FAILED {group}/{name} rc={rc}")
        return None
    if folds == "eval":
        import re
        m = re.findall(r"Final Validation Score: ([0-9.]+)", (d / "log.txt").read_text())
        res = dict(mae=float(m[-1]), seconds=time.time() - t0, sha=ts._sha(d / "submission.csv"))
        (d / "result.json").write_text(json.dumps(res))
    res = json.loads((d / "result.json").read_text())
    ts._log(f"done {group}/{name} MAE {res['mae']:.6f} ({res['seconds']:.0f} s)")
    return res


# --------------------------------------------------------------------------- steps that differ from tune_solution

def setup() -> None:
    n = _node()
    ts.setup()  # source_solution.py already exists, so it is not overwritten
    src = (ROOT / "source_solution.py").read_text()
    space_, default, _ = build_space(src)
    same = ast.dump(ast.parse(render(default))) == ast.dump(ast.parse(src))
    if not same:
        raise SystemExit("render(DEFAULT) is not the source program")
    ts._log(f"setup: node {n['id']} step {n['step']} metric {n['metric']:.6f} journal {n['journal']}; "
            f"render(DEFAULT) == source (AST); candidates {list(space_)}")


def space() -> None:
    """tune_solution.space with band LOW/WIDTH pairs kept together."""
    base = ROOT / "space" / "DEFAULT" / "predictions.csv"
    launch("space", "DEFAULT", ts.DEFAULT, "val52", "cut")
    names = list(ts.SPACE)
    threads = [threading.Thread(target=launch, args=("space", n, {**ts.DEFAULT, n: ts.PROBE[n]}, "val52", "cut"))
               for n in names]
    [t.start() for t in threads]
    [t.join() for t in threads]
    used, dropped = {}, []
    for n in names:
        p = ROOT / "space" / n / "predictions.csv"
        assert p.exists(), n
        if ts._same(p, base):
            dropped.append(n)
        else:
            used[n] = ts.SPACE[n]
    for band in BANDS:
        lo, w = band + "_LOW", band + "_WIDTH"
        if lo in ts.SPACE and (lo in used) != (w in used):
            used[lo], used[w] = ts.SPACE[lo], ts.SPACE[w]
            dropped = [x for x in dropped if x not in (lo, w)]
    used = {k: used[k] for k in names if k in used}
    spec = dict(space={k: dict(kind=v[0], spec=list(v[1]), default=v[2]) for k, v in used.items()},
                dropped_unused=dropped, default=ts.DEFAULT)
    (ROOT / "hpo_space.json").write_text(json.dumps(spec, indent=1))
    ts._log(f"space: tuned {list(used)}; dropped {dropped}")


def report() -> None:
    sys.path.insert(0, str(ML))
    import pandas as pd
    from engine.validation.harf_validator import validate_harf_submission
    from harf_runtime import constants as C

    n = json.loads((ROOT / "node.json").read_text())
    b = json.loads((ROOT / "hpo_best.json").read_text())
    rows = []
    for label, d, kind in ((f"node {NODE} tuned (fair)", ROOT / "final/f_a",
                            f"tuned on pre-2023 val (val MAE {b['val_mae']:.3f})"),
                           (f"node {NODE} original", ROOT / "check/eval_default",
                            f"constants chosen with eval-period scores (val MAE {b['default_val_mae']:.3f})")):
        code = (d / "solution.py").read_text()
        v = validate_harf_submission(submission_path=d / "submission.csv", data_dir=ts.DATA, code=code,
                                     baseline_metrics=C.EVAL168_LEGACY_BASELINE, require_hpo_contract=False)
        m = v.get("metrics", {})
        rows.append(dict(model=label, node_id=n["id"], kind=kind, feasible=v.get("feasible"),
                         **{k: m[k] for k in sorted(m) if isinstance(m[k], (int, float))},
                         guardrails="; ".join(v.get("guardrail_messages", []))))
    pd.DataFrame(rows).to_csv(ROOT / "summary.csv", index=False)
    ts._log("report:\n" + pd.DataFrame(rows).to_string())


def probe_check() -> None:
    """Offline: defaults, render round trip and that every probe render compiles (no runs)."""
    src = (ROOT / "source_solution.py").read_text()
    sp, default, probe = build_space(src)
    assert ast.dump(ast.parse(render(default))) == ast.dump(ast.parse(src))
    for k in sp:
        compile(render({**default, k: probe[k]}), f"{k}.py", "exec")
        assert render({**default, k: probe[k]}) != render(default), k
    print(NODE, "ok", {k: default[k] for k in sp})


# --------------------------------------------------------------------------- wire into tune_solution

def _bind() -> None:
    if not (ROOT / "source_solution.py").exists():
        _node()
    sp, default, probe = build_space((ROOT / "source_solution.py").read_text())
    ts.SPACE, ts.DEFAULT, ts.PROBE = sp, default, probe
    ts.SOURCE = None  # setup must not copy the ce95e3ef source
    ts.SOURCE_MAE = _node()["metric"]
    ts.constants, ts.render, ts.launch = constants, render, launch
    ts.SLOTS = 2


if __name__ == "__main__":
    _bind()
    steps = {"setup": setup, "check": ts.check, "space": space, "tune": ts.tune, "best": ts.best, "final": ts.final,
             "report": report, "probe_check": probe_check}
    steps[sys.argv[1]]()
