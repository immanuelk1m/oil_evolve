"""Freeze the selection: simplified_solution.py must equal the armed final set byte for byte and be causal."""
import json
import sys
import time

import ablate as A

sys.path.insert(0, str(A.ML))
from engine.validation.harf_validator import check_harf_architecture_compliance, compute_harf_complexity_stats
from hpo.solution_run import Runner, truncation_check

S = A.HERE / "simplified_solution.py"
off = json.loads((A.RES / "search_bwd.json").read_text())["off"] + ["stress_move"]  # unused once the regime is gone
armed = A.run(json.loads((A.RES / "search_bwd.json").read_text())["off"])
simple = A.run([], script=S, tag="SIMPLIFIED_" + A.sha(S)[:8])
assert armed["sha"] == simple["sha"], "simplified differs from the armed final set"
assert A.ok(simple)
folder = A.RUNS / ("SIMPLIFIED_" + A.sha(S)[:8])
origins = ["2017-12-18", "2020-03-09", "2020-04-20", "2022-02-21", "2022-12-05"]
causal = truncation_check(Runner(slots=4), folder / "causal", S.read_text(), A.DAT / "df_until_2023-01-02.csv",
                          A.DAT / "fold_val260.csv", folder / "predictions.csv", origins, tolerance=1e-4)
A.log(f"causal: {causal}")
assert causal["ok"]
code = S.read_text()
ok, why = check_harf_architecture_compliance(code, require_hpo_contract=False)
assert ok, why
out = dict(sha256=A.sha(S), frozen_at=time.strftime("%F %T"), off=off, kept=[a for a in A.arms() if a not in off],
           rel=A.rel(simple), score=simple, base=A.base(), complexity=compute_harf_complexity_stats(code),
           complexity_original=compute_harf_complexity_stats((A.HERE / "source_solution.py").read_text()), causal=causal)
(A.RES / "selection.json").write_text(json.dumps(out, indent=1))
A.log(f"frozen: {len(off)} arms off, {out['complexity']}")
