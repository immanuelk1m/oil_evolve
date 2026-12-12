"""Run hpo/tune_node.py's steps on node `prone14` (harf_task/seed_harf_prone14_sub.py, the 14-variable seed of the
harf_claude_vars14 runs), whose id is not 8 hex characters. Same search-space rules, trial count, sampler seed and
folds as the node runs; data from harf_task/data14, the 14-variable file the node was evaluated on.
Results go to runs/hpo_20261209_prone14 (the folder pattern leaderboard_nodes.py reads).

    python hpo/tune_prone14.py <setup|check|space|tune|best|final|report|probe_check>
"""

from __future__ import annotations

import json
import os
import shutil
import sys

os.environ["HPO_NODE"] = "00000000"  # passes tune_node's import check; NODE and ROOT are replaced below
import tune_node as tn  # noqa: E402
import tune_solution as ts  # noqa: E402

NAME = "prone14"
SOURCE = tn.ML / "harf_task" / "seed_harf_prone14_sub.py"
SOURCE_SHA = "64ab2e58c6e1b224b31c4da2dc08b5d4368d554c5a6041334dab0babde11616c"
SOURCE_MAE = 3.647105229218764  # journal of runs/20261210_220209_harf_claude_vars14_resume89_step11, node prone14

tn.NODE = NAME
tn.ROOT = ts.ROOT = tn.ML / "runs" / f"hpo_20261209_{NAME}"
ts.DATA = tn.ML / "harf_task" / "data14"
tn._tokens = lambda: 4  # at most 4 runs at once: the baseline_v3 jobs share this machine's memory

if not (tn.ROOT / "node.json").exists():
    if ts._sha(SOURCE) != SOURCE_SHA:
        raise RuntimeError(f"{SOURCE}: changed since the node was evaluated")
    tn.ROOT.mkdir(parents=True, exist_ok=True)
    shutil.copy2(SOURCE, tn.ROOT / "source_solution.py")
    meta = dict(id=NAME, step=1, metric=SOURCE_MAE, journal=str(SOURCE), source_sha256=SOURCE_SHA)
    (tn.ROOT / "node.json").write_text(json.dumps(meta, indent=1))

tn._bind()
STEPS = {"setup": tn.setup, "check": ts.check, "space": tn.space, "tune": ts.tune, "best": ts.best,
         "final": ts.final, "report": tn.report, "probe_check": tn.probe_check}
STEPS[sys.argv[1]]()
