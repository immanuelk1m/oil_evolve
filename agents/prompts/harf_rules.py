"""HARF rules, stated once for every prompt that needs them (guideline, environment, code review, leakage audit).

The validation dates and counts come from harf_runtime.constants.
"""

from harf_runtime import constants as C

VALIDATION = (
    f"`val260` uses {C.VAL260_ORIGINS} rolling pre-2023 origins ({C.VAL260_START} .. {C.VAL260_END}) and "
    f"{C.VAL260_ROWS:,} predictions in five nested walk-forward blocks. B1..B4 form `pre208`. B5 is `val52` "
    f"({C.VAL52_START} .. {C.VAL52_END}, {C.VAL52_ROWS} predictions). Data is physically cut at {C.VAL_FIRST_EVAL}."
)
# (validator metric name, label): hard maxima = the seed node's own measured values on the same origins
GUARDRAIL_METRICS = (("rmse_all", "Full RMSE"), ("volatile_mae", "Volatile MAE"), ("volatile_rmse", "Volatile RMSE"))
WINDOW_GUARDRAIL_METRICS = (("rmse", "Full RMSE"), ("vol_mae", "Volatile MAE"),
                            ("vol_rmse", "Volatile RMSE"), ("calm_mae", "Calm MAE"))


def guardrails(baseline_metrics: dict | None = None) -> list[str]:
    """The non-regression limits, with the seed's values once they are measured."""
    if baseline_metrics is None or "pre208_rmse" in baseline_metrics:
        limits = []
        for window in ("pre208", "val52"):
            for suffix, label in WINDOW_GUARDRAIL_METRICS:
                value = (baseline_metrics or {}).get(f"{window}_{suffix}")
                seed = f" ({value:.6f})" if value is not None else ""
                limits.append(f"{window} {label} must stay within tolerance of the seed{seed}")
        return limits
    return [f"{label} <= the seed's {label}" + (f" ({baseline_metrics[key]:.6f})" if baseline_metrics else "")
            for key, label in GUARDRAIL_METRICS]


SUBMISSION_COLUMNS = "origin_date,target,horizon,pred_price"

ARCHITECTURE = (
    "Every forecast comes from zero-shot `amazon/chronos-2` (run by `harf_runtime.run_origins`) on contexts built "
    "with causal historical analog retrieval (HARF) over `df.csv`'s 14 variables."
)
# df.csv (harf_task/data14) holds only dt + these 14 columns; any other column name raises KeyError.
VARIABLES = (
    "`df.csv` holds ONLY `dt` + these 14 variables, no others exist: targets "
    + ", ".join(f"`{v}`" for v in C.OIL_TARGETS)
    + "; macro `Idx_SnPVIX`; policy/geopolitical `USEPUINDXD`, `GPRD`, `GPRD_ACT`, `GPRD_THREAT`, `N10D`; refined "
    "products `Com_Petronet_Gasoline_92RON`, `Com_Petronet_HSFO_180cst_3_5pct`, `Com_Petronet_Kerosene`, "
    "`Com_Petronet_Naphtha`. New signals must be derived from these (spreads, cracks vs Dubai, changes, volatility)."
)
FORBIDDEN = [
    "model ensembling or averaging/blending/stacking predictions across models, seeds or Chronos runs",
    "supervised ML predictors (LightGBM, XGBoost, CatBoost, Ridge, Lasso, LinearRegression, RandomForest, MLP, SVR, "
    "ARIMA, Prophet)",
    "fine-tuning or gradient updates (`.backward()`, `optimizer.step()`, `Trainer`)",
    "analog-only fallbacks that bypass Chronos-2, constants, placeholders or dummy values",
    "subprocess / `os.system` / `os.popen` calls (no self-ablation runs inside the script)",
]

# What the solution gets from the fixed runtime and what it must leave to it.
RUNTIME = [
    "`harf_runtime` is fixed infrastructure (not part of the solution, not editable). Import from it: "
    "`from harf_runtime import load_data, run_origins, finish, ...`.",
    "`raw, folds = load_data()` returns the weekly panel (from 2011-01-01) and the fold table. It is the only data "
    "source: never open files, name data paths or download anything (the validator rejects it).",
    "`preds = run_origins(build_inputs, folds)`: `build_inputs(origin_idx) -> (context_df, future_df)` is the "
    "solution's module-level function, a pure function of `origin_idx` and data prepared before the call "
    "(columns `id`, `timestamp`, the 4 `OIL_TARGETS`, covariates; one series id per origin). The runtime builds all "
    "origins in parallel CPU worker processes and forecasts them jointly (cross-learning over the 4 crudes, median "
    "quantile) with Chronos-2 in float32 on every CUDA GPU. `quantile=` may be passed.",
    "`finish(df, folds, preds, started)` writes the submission where the evaluator expects it, checks it (one "
    "finite positive row per origin x target x horizon) and prints `Final Validation Score: <Full MAE>` as the last line.",
    "Reusable helpers (a solution may define its own variants instead): `EPS`, `HORIZON`, `OIL_TARGETS`, "
    "`causal_fill_numeric`, `safe_log_return`, `rolling_robust_z`, `rolling_drawdown`, `quantile_bins`, `discrete_mi`.",
    "Never import `chronos`, load or call Chronos-2 (`from_pretrained`, `predict_df`, `predict_quantiles`), pick "
    "devices, or write the submission/score yourself: the validator rejects it. Keep all work inside `main()` "
    "under `if __name__ == '__main__':` (the runtime starts worker processes).",
]

CAUSALITY = [
    f"At each of the {C.VAL260_ORIGINS} rolling origins `t` (`{C.VAL260_START}` .. `{C.VAL260_END}`), only rows `<= t` "
    "may be observed.",
    "Candidate historical KB windows (`o - L + 1 .. o + H`) must end strictly before the query history start "
    "(`o + H < t - L + 1`).",
    "Mutual information / covariate selection / feature ranking must use `train_end <= t - H`, so prices after `t` "
    "are never touched.",
    "Scalers and missing-value fills must be strictly causal (`ffill`/expanding/rolling up to `t`; never `bfill` or "
    "full-dataset statistics).",
    "`future_df` must not contain realized covariates from `t+1..t+4` (only causal origin values, step indicators, "
    "or causal analog-derived features).",
    "Apply the same causal rules in all five blocks. Reject calendar, year, event and absolute price-level special cases.",
]

# The contract engine/validation/hpo_contract.py enforces and hpo/auto_hpo.py tunes.
HPO_CONTRACT = [
    "Every solution declares two module-level literal dicts, each assigned exactly once: `PARAMS` (the values it "
    "runs with) and `HPO_SPACE` (the range an automated HPO may try after the architecture search). The AST guard "
    "rejects a solution without them.",
    "Every tunable numeric constant (context length, K, pool size, covariate count, decay, rolling windows, regime "
    "thresholds and bands, penalties, blend weights) goes into BOTH and is read as `PARAMS[\"NAME\"]` (or a module "
    "constant `NAME = PARAMS[\"NAME\"]` that the code uses). When you add a constant, register it; when you remove "
    "its mechanism, remove it from both.",
    "3 to 12 entries, with each default inside its range. Kinds include `{\"kind\": \"int\"|\"float\"|\"logfloat\", \"low\": .., "
    "\"high\": ..}`, `{\"kind\": \"cat\", \"choices\": [..]}`, or for a `(low, high)` threshold pair `{\"kind\": "
    "\"band\", \"low\": [min, max], \"width\": [min, max], \"high_max\": ..}`.",
    "Required axes: at least one context length (`HISTORY_LENGTH`, `CONTEXT_LENGTH`, `CALM_HISTORY` or "
    "`ACTIVE_HISTORY`, integers within 4..96), and whichever of `FIXED_K`/`ACTIVE_K`/`K`, "
    "`CANDIDATE_POOL_SIZE`/`POOL_SIZE`, `MAX_CHRONOS_COVARIATES`/`COVARIATE_COUNT`, `POINT_DECAY` the solution has.",
    "The code must run for every value in the ranges, and every entry must change the predictions. Use wide, honest "
    "ranges. The HPO tunes the numbers, so spend search steps on mechanisms.",
]

# The adoption rule engine/ablation_gate.py enforces.
ADOPTION_GATE = [
    "The automatic adoption gate measures six-metric transfer across B1..B5 using Full, Volatile and Stable errors. "
    "F1..F3 compare in-sample (IS) rank with held-out (OOS) rank as the training window expands across blocks. "
    "Both pre208 and val52 must meet their own non-regression guardrails and preserve rank parity.",
    "Adoption uses a paired moving-block bootstrap over origin losses. Added parameters and branches raise the "
    "required OOS probability of improvement. Both validation windows need evidence of gains.",
    "The top-2 origin jackknife removes the two most favorable origins. The gain must survive. The Fast Nested HPO "
    "Transfer Probe rejects an arm whose small parameter search degrades held-out L6 or IS-to-OOS rank stability.",
    "Provisional candidates must clear the guardrails and show transfer gains. Build on one controlled mechanism per "
    "step. Replace or remove failed arms. Reject calendar, price-level and episode-specific rules or stacked arms.",
    "Code removal must preserve the transfer score and meet strict non-regression on all six metrics in each of "
    "pre208 and val52. Identical predictions count as a duplicate.",
]


def bullets(lines: list[str], mark: str = "• ") -> list[str]:
    return [mark + line for line in lines]
