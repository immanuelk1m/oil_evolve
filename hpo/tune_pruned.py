"""Run hpo/tune_node.py's steps on 0f195409_abulation/simplified_solution.py (the pruned 0f195409), which is not a
journal node. Same search-space rules, trial count, sampler seed and folds as the node runs.
Results go to runs/hpo_20261209_0f195409_prune.

    python hpo/tune_pruned.py <setup|check|space|tune|best|final|report|probe_check>
"""

from __future__ import annotations

import json
import os
import shutil
import sys

os.environ["HPO_NODE"] = "0f195409"  # passes tune_node's import check; NODE and ROOT are replaced below
import tune_node as tn  # noqa: E402
import tune_solution as ts  # noqa: E402

NAME = "0f195409_prune"
SOURCE = tn.ML / "0f195409_abulation" / "simplified_solution.py"
SOURCE_SHA = "33e67ca1686ca96cee5cb1164f3723b445c9c867cde21926bf265bf2ac7c4e74"
SOURCE_MAE = 3.508225353195516  # 0f195409_abulation/runs/SIMPLIFIED_33e67ca1_eval/result.json

tn.NODE = NAME
tn.ROOT = ts.ROOT = tn.ML / "runs" / f"hpo_20261209_{NAME}"

if not (tn.ROOT / "node.json").exists():
    if ts._sha(SOURCE) != SOURCE_SHA:
        raise RuntimeError(f"{SOURCE}: changed since the ablation evaluated it")
    tn.ROOT.mkdir(parents=True, exist_ok=True)
    shutil.copy2(SOURCE, tn.ROOT / "source_solution.py")
    meta = dict(id=NAME, step=None, metric=SOURCE_MAE, journal=str(SOURCE), source_sha256=SOURCE_SHA)
    (tn.ROOT / "node.json").write_text(json.dumps(meta, indent=1))

tn._bind()
STEPS = {"setup": tn.setup, "check": ts.check, "space": tn.space, "tune": ts.tune, "best": ts.best,
         "final": ts.final, "report": tn.report, "probe_check": tn.probe_check}
STEPS[sys.argv[1]]()
