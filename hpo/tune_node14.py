"""hpo/tune_node.py for nodes of the 14-variable runs (harf_claude_vars14*): the same steps and rules, with data from
harf_task/data14, the file those nodes were evaluated on. At most 8 runs at once (shared machine).

    HPO_NODE=<first 8 hex of the node id> python hpo/tune_node14.py <setup|check|space|tune|best|final|report|probe_check>
"""

import sys

import tune_node as tn
import tune_solution as ts

ts.DATA = tn.ML / "harf_task" / "data14"
tn._tokens = lambda: 8
tn._bind()
STEPS = {"setup": tn.setup, "check": ts.check, "space": tn.space, "tune": ts.tune, "best": ts.best,
         "final": ts.final, "report": tn.report, "probe_check": tn.probe_check}
STEPS[sys.argv[1]]()
