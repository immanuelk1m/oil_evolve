"""Tune and evaluate 252ba364_ablation/simplified_solution.py (the simplified node 252ba364): hpo/tune_node.py's search
space, trial count, sampler seed and folds on harf_task/data14. Results go to runs/hpo_20261211_252ba364_slim.

Unlike tune_node.py, nothing but the tuned model ever runs on the evaluation origins: `check` has no eval run and
`report` has no row for the untuned constants.

    python hpo/tune_252ba364_slim.py <setup|check|space|tune|best|final|report>
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import threading

os.environ["HPO_NODE"] = "252ba364"  # passes tune_node's import check; NODE and ROOT are replaced below
import tune_node as tn  # noqa: E402
import tune_solution as ts  # noqa: E402

NAME = "252ba364_slim"
LABEL = f"HARF node {NAME} tuned (pre-2023 val, fair)"
ABL = tn.ML / "252ba364_ablation"
SOURCE = ABL / "simplified_solution.py"

tn.NODE = NAME
tn.ROOT = ts.ROOT = tn.ML / "runs" / f"hpo_20261211_{NAME}"
ts.DATA = tn.ML / "harf_task" / "data14"
tn._tokens = lambda: 8

if not (tn.ROOT / "node.json").exists():
    frozen = json.loads((ABL / "results" / "selection.json").read_text())  # written when the selection was frozen
    if ts._sha(SOURCE) != frozen["sha256"]:
        raise RuntimeError(f"{SOURCE}: changed since the selection was frozen")
    tn.ROOT.mkdir(parents=True, exist_ok=True)
    shutil.copy2(SOURCE, tn.ROOT / "source_solution.py")
    meta = dict(id=NAME, step=None, metric=None, journal=str(SOURCE), source_sha256=frozen["sha256"])
    (tn.ROOT / "node.json").write_text(json.dumps(meta, indent=1))


def setup() -> None:
    import ast

    ts.setup()
    src = (tn.ROOT / "source_solution.py").read_text()
    default = tn.build_space(src)[1]
    if ast.dump(ast.parse(tn.render(default))) != ast.dump(ast.parse(src)):
        raise SystemExit("render(DEFAULT) is not the source program")
    ts._log(f"setup: render(DEFAULT) == source (AST); candidates {list(default)}")


def check() -> None:
    """Pre-2023 origins only: cut vs full data identical, concurrent vs single identical."""
    ts.launch("check", "cut_v2", ts.DEFAULT, "val2", "cut")
    ts.launch("check", "full_v2", ts.DEFAULT, "val2", "full")
    runs = [threading.Thread(target=ts.launch, args=("check", f"par_v2_{i}", ts.DEFAULT, "val2", "cut", i))
            for i in (0, 1)]
    [t.start() for t in runs]
    [t.join() for t in runs]
    p = {n: tn.ROOT / "check" / n / "predictions.csv" for n in ("cut_v2", "full_v2", "par_v2_0", "par_v2_1")}
    out = {"cut_eq_full": ts._same(p["cut_v2"], p["full_v2"]),
           "parallel_eq_single": all(ts._same(p[f"par_v2_{i}"], p["cut_v2"]) for i in (0, 1))}
    (tn.ROOT / "check.json").write_text(json.dumps(out, indent=1))
    ts._log(f"check: {out}")
    if not all(out.values()):
        raise SystemExit("pre-trial check failed")


def report() -> None:
    sys.path.insert(0, str(tn.ML))
    from engine.validation.harf_validator import validate_harf_submission
    from harf_runtime import constants as C

    d = tn.ROOT / "final/f_a"
    v = validate_harf_submission(submission_path=d / "submission.csv", data_dir=ts.DATA,
                                 code=(d / "solution.py").read_text(),
                                 baseline_metrics=C.EVAL168_LEGACY_BASELINE, require_hpo_contract=False)
    m = v["metrics"]
    row = {"MAE_full": m["mae_all"], "MSE_full": m["mse_all"], "MAE_volatile": m["volatile_mae"],
           "MSE_volatile": m["volatile_rmse"] ** 2, "MAE_stable": m["calm_mae"], "MSE_stable": m["calm_rmse"] ** 2}
    out = dict(label=LABEL, row=row, feasible=v.get("feasible"), guardrails=v.get("guardrail_messages", []),
               complexity=v.get("complexity"), metrics={k: x for k, x in m.items() if isinstance(x, (int, float))},
               best=json.loads((tn.ROOT / "hpo_best.json").read_text()))
    (tn.ROOT / "summary.json").write_text(json.dumps(out, indent=1, default=str))
    ts._log("report: " + json.dumps(dict(row=row, feasible=out["feasible"], guardrails=out["guardrails"])))


tn._bind()
STEPS = {"setup": setup, "check": check, "space": tn.space, "tune": ts.tune, "best": ts.best, "final": ts.final,
         "report": report}
STEPS[sys.argv[1]]()
