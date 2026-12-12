"""252ba364_slim vs 252ba364 (tuned) and Naive on the 168 evaluation origins: paired moving-block bootstrap over origins.

Reads saved predictions only."""
import sys
from pathlib import Path

import pandas as pd

ML = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ML))
from hpo import sealed_eval as S  # noqa: E402

D = ML / "harf_task/data14"
truth = S.load_truth(D / "df.csv", D / "fold_table.csv")
volatile, info = S.volatile_flags(pd.read_csv(D / "df.csv"), truth)
err = lambda p: S.errors_of(S.read_submission(p), truth)  # noqa: E731
ours = err(ML / "runs/hpo_20261211_252ba364_slim/final/f_a/submission.csv")
other = {"252ba364": err(ML / "runs/hpo_20261209_252ba364/final/f_a/submission.csv")}
for m, e in {"slim": ours, **other}.items():
    print(m, S.score_row(e, volatile))
import numpy as np  # noqa: E402

ci = S.paired_bootstrap(ours, {m: e[None] if e.ndim == 1 else e for m, e in other.items()}, volatile)
ci.to_csv(Path(__file__).with_name("results") / "bootstrap_ci.csv", index=False)
print(ci.to_string())
d = pd.DataFrame({"o": truth["origin_date"], "d": np.abs(ours).ravel() - np.abs(other["252ba364"]).ravel(), "v": volatile})
d["year"] = pd.to_datetime(d.o).dt.year
print(d.groupby("year").d.mean(), d.groupby("v").d.agg(["mean", "sum", "size"]))
w = d.groupby("o").d.sum().sort_values()
print("origins worse", (w > 0).sum(), "better", (w < 0).sum(), "\n", w.tail(6), w.head(4), w.sum())
