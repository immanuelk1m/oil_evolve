"""Deterministic in-process HARF validator (zero HTTP / zero external API).

Cleanly separates:
1. `execution_valid` — AST pure-HARF compliance + exact 2,688-row schema + finite positive values + score match.
2. `feasible` — non-regression on Full RMSE, Volatile MAE, and Volatile RMSE (tolerance: GPU vs CPU fp32 rounding).
3. `search_score` — continuous penalized objective preserving near-miss signal for MCTS/improve/evolution/GlobalMemory
   (equals exact Full MAE whenever `feasible=True`).
4. `pred_hash` — SHA-256 fingerprint of rounded predictions to block seed-revert / identical-prediction duplicates.
5. Rich Calm vs Volatile P&L decomposition + top worst volatile origin diagnostics.
"""

from __future__ import annotations

import ast
import hashlib
import logging
import math
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger("MLEvolve")

from harf_runtime import constants as C  # one copy of the task constants, shared with runtime/prompts/monitor

# Sums behind the Calm/Volatile P&L decomposition
_CALM_SUM_AE = C.BASELINE_CALM_MAE * C.CALM_ROWS
_CALM_SUM_SE = C.BASELINE_CALM_RMSE ** 2 * C.CALM_ROWS
_VOL_SUM_AE = C.BASELINE_VOLATILE_MAE * C.VOLATILE_ROWS
_VOL_SUM_SE = C.BASELINE_VOLATILE_RMSE ** 2 * C.VOLATILE_ROWS

# Fixed penalty weights for continuous search_score (feasible candidates have excess == 0 -> search_score == mae_all)
PENALTY_W_RMSE = 2.0
PENALTY_W_VOL_MAE = 0.5
PENALTY_W_VOL_RMSE = 0.5

_FORBIDDEN_IMPORT_ROOTS = {
    "subprocess",
    "lightgbm",
    "xgboost",
    "catboost",
    "statsmodels",
    "prophet",
    "autogluon",
    "optuna",
    "pmdarima",
    "neuralforecast",
    "darts",
    "gluonts",
    "sktime",
    "openai",
    "anthropic",
}

_FORBIDDEN_SUBMODULES = (
    "google.genai",
    "google.generativeai",
    "sklearn.ensemble",
    "sklearn.linear_model",
    "sklearn.tree",
    "sklearn.svm",
    "sklearn.neural_network",
    "sklearn.neighbors",
    "sklearn.gaussian_process",
    "sklearn.cross_decomposition",
    "sklearn.kernel_ridge",
    "sklearn.naive_bayes",
)

_FORBIDDEN_CALL_NAMES = {
    "LGBMRegressor",
    "XGBRegressor",
    "CatBoostRegressor",
    "RandomForestRegressor",
    "ExtraTreesRegressor",
    "GradientBoostingRegressor",
    "HistGradientBoostingRegressor",
    "AdaBoostRegressor",
    "BaggingRegressor",
    "VotingRegressor",
    "StackingRegressor",
    "Ridge",
    "RidgeCV",
    "Lasso",
    "LassoCV",
    "ElasticNet",
    "LinearRegression",
    "SGDRegressor",
    "HuberRegressor",
    "BayesianRidge",
    "MLPRegressor",
    "SVR",
    "NuSVR",
    "LinearSVR",
    "KNeighborsRegressor",
    "DecisionTreeRegressor",
    "ARIMA",
    "SARIMAX",
    "ExponentialSmoothing",
    "Trainer",
}

_FORBIDDEN_ATTR_CALLS = {
    "backward",
    "zero_grad",
    "fit_predict",
}


def compute_normalized_code_hash(code: str) -> str:
    """Whitespace-normalized SHA-256 hash for global code deduplication across the search tree."""
    lines = [line.strip() for line in (code or "").splitlines() if line.strip() and not line.strip().startswith("#")]
    normalized = "\n".join(lines)
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:16]


def _os_aliases(tree: ast.AST) -> dict[str, str]:
    aliases = {"os": "os"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "os":
                    aliases[alias.asname or "os"] = "os"
        elif isinstance(node, ast.ImportFrom) and node.module == "os" and not node.level:
            for alias in node.names:
                aliases[alias.asname or alias.name] = f"os.{alias.name}"
    return aliases


def _qualified_name(node: ast.AST, aliases: dict[str, str]) -> str:
    if isinstance(node, ast.Name):
        return aliases.get(node.id, node.id)
    if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
        return f"{aliases.get(node.value.id, node.value.id)}.{node.attr}"
    return ""


def compute_harf_complexity_stats(code: str) -> dict[str, int]:
    """Count physical code lines and structural nodes. Invalid syntax has no AST."""
    stats = {
        "code_lines": sum(bool(s) and not s.startswith("#") for s in map(str.strip, code.splitlines())),
        "ast_statements": 0,
        "num_functions": 0,
        "num_branches": 0,
        "num_env_switches": 0,
    }
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return stats
    aliases = _os_aliases(tree)
    for node in ast.walk(tree):
        stats["ast_statements"] += isinstance(node, ast.stmt)
        stats["num_functions"] += isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        stats["num_branches"] += isinstance(node, (ast.If, ast.IfExp))
        stats["num_env_switches"] += _qualified_name(node, aliases) in {"os.environ", "os.getenv"}
    return stats


_CHRONOS_CALLS = {"from_pretrained", "predict_df", "predict_quantiles"}
_RUNTIME_CALLS = ("run_origins", "finish")


def _module_violations(module: str, label: str) -> list[str]:
    root = module.split(".", 1)[0]
    found = []
    if root in _FORBIDDEN_IMPORT_ROOTS:
        found.append(f"Forbidden package import: {label} (only pure zero-shot Chronos-2 + Retrieval allowed)")
    if any(module == sub or module.startswith(sub + ".") for sub in _FORBIDDEN_SUBMODULES):
        found.append(f"Forbidden supervised/ensemble/API module import: {label}")
    if root == "chronos":
        found.append(f"Import {label}: Chronos-2 is loaded and run on the GPUs by harf_runtime, not by the solution.")
    return found


def check_harf_architecture_compliance(code: str) -> tuple[bool, list[str]]:
    """Static AST check: model logic only (no supervised models, training, ensembling or subprocesses), with
    Chronos-2 loading/forecasting and the submission left to harf_runtime (`run_origins` + `finish`)."""
    violations: list[str] = []
    if not code or not code.strip():
        return False, ["Empty code."]

    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return False, [f"SyntaxError in candidate code: {exc}"]

    aliases = _os_aliases(tree)
    uses_runtime = False
    runtime_calls: set[str] = set()

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                violations += _module_violations(alias.name, f"'{alias.name}'")
                uses_runtime |= alias.name.split(".", 1)[0] == "harf_runtime"

        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            violations += _module_violations(mod, f"'from {mod} import ...'")
            uses_runtime |= mod.split(".", 1)[0] == "harf_runtime"
            for alias in node.names:
                if alias.name in _FORBIDDEN_CALL_NAMES:
                    violations.append(f"Forbidden supervised/ensemble model import: '{alias.name}'")

        elif isinstance(node, ast.Call):
            name = _qualified_name(node.func, aliases)
            if name.startswith("subprocess.") or name in {"os.system", "os.popen"}:
                violations.append(f"Forbidden process execution: {name}()")
            is_attr = isinstance(node.func, ast.Attribute)
            callee = node.func.attr if is_attr else getattr(node.func, "id", "")
            if callee in _FORBIDDEN_CALL_NAMES:
                violations.append(f"Forbidden supervised/ensemble predictor call: '{callee}()'")
            if is_attr and callee in _FORBIDDEN_ATTR_CALLS:
                violations.append(f"Forbidden training/fine-tuning call: '.{callee}()' (Chronos-2 must be strictly zero-shot)")
            if callee in _CHRONOS_CALLS:
                violations.append(f"Chronos-2 call '{callee}()' in the solution: loading and forecasting on the GPUs "
                                  "are harf_runtime's job (`run_origins`).")
            if callee in _RUNTIME_CALLS:
                runtime_calls.add(callee)

    if not uses_runtime:
        violations.append("Missing `from harf_runtime import ...`: data loading, Chronos-2 on the GPUs and the "
                          "submission go through harf_runtime.")
    if not any(isinstance(n, ast.If) and "__main__" in ast.unparse(n.test) for n in tree.body):
        violations.append("Missing `if __name__ == '__main__':` guard: harf_runtime starts worker processes that "
                          "import the script, so all work must run from `main()` under the guard.")
    for fn in _RUNTIME_CALLS:
        if fn not in runtime_calls:
            violations.append(f"No `{fn}(...)` call: the solution must forecast with harf_runtime.run_origins and "
                              "write the submission with harf_runtime.finish.")

    ensemble_patterns = [
        (r"\bensemble[_\s]*(pred|forecast|weight|blend)", "Explicit prediction ensembling variable/function detected"),
        (r"\bblended[_\s]*pred", "Explicit prediction blending detected"),
        (r"\bstack(ed|ing)[_\s]*pred", "Explicit prediction stacking detected"),
    ]
    for pat, msg in ensemble_patterns:
        if re.search(pat, code, flags=re.IGNORECASE):
            violations.append(f"{msg} (pattern `{pat}` — ensembling is strictly forbidden)")

    if re.search(r"\btorch\.optim\b", code):
        violations.append("`torch.optim` detected — fine-tuning/training is strictly forbidden (zero-shot only).")

    return len(violations) == 0, violations


def _compute_volatile_pairs(df: pd.DataFrame) -> tuple[set[tuple[str, str]], dict[str, float]]:
    """Compute pre-2023 90th-percentile volatile (origin_date, target) pairs per EVALUATION.md."""
    df_sorted = df.sort_values("dt").reset_index(drop=True)
    dt_str = pd.to_datetime(df_sorted["dt"]).dt.strftime("%Y-%m-%d").tolist()
    n = len(df_sorted)

    pre_returns: dict[str, list[float]] = {t: [] for t in C.OIL_TARGETS}
    eval_returns: list[tuple[str, str, float]] = []

    for i in range(0, n - C.HORIZON):
        dt = dt_str[i]
        for t in C.OIL_TARGETS:
            p0 = float(df_sorted.loc[i, t])
            p4 = float(df_sorted.loc[i + C.HORIZON, t])
            r = abs(math.log(max(p4, 1e-12)) - math.log(max(p0, 1e-12)))
            if dt < C.EVAL_START:
                pre_returns[t].append(r)
            else:
                eval_returns.append((dt, t, r))

    thresholds = {t: float(np.quantile(pre_returns[t], 0.90)) for t in C.OIL_TARGETS}
    volatile_pairs = {(dt, t) for dt, t, r in eval_returns if r > thresholds[t]}
    return volatile_pairs, thresholds


def _fail(result: dict[str, Any], category: str, message: str) -> dict[str, Any]:
    result["error_category"] = category
    result["error"] = message
    return result


def validate_harf_submission(
    *,
    submission_path: Path,
    data_dir: Path,
    reported_score: float | None = None,
    code: str | None = None,
    score_tolerance: float = 1e-4,
    enforce_guardrails: bool = True,
) -> dict[str, Any]:
    """Validate HARF submission with clean separation of execution_valid, feasible, and search_score."""
    result: dict[str, Any] = {
        "execution_valid": False,
        "is_valid": False,
        "feasible": False,
        "error": "",
        "error_category": "",
        "guardrail_messages": [],
        "guardrail_excess": {},
        "search_score": None,
        "pred_hash": None,
        "metrics": {},
    }

    # 1. Static AST architecture compliance check
    if code is not None:
        result["complexity"] = compute_harf_complexity_stats(code)
        arch_ok, arch_violations = check_harf_architecture_compliance(code)
        if not arch_ok:
            return _fail(result, "ARCHITECTURE_VIOLATION", (
                "Code violated the STRICT Pure Zero-Shot Chronos-2 + Causal Retrieval (NO Ensembling) policy:\n"
                + "\n".join(f"- {v}" for v in arch_violations)
            ))

    # 2. Submission existence & readability
    if not submission_path.exists():
        return _fail(result, "FORMAT_ERROR", f"Submission file not found at {submission_path}")

    try:
        sub = pd.read_csv(submission_path)
    except Exception as exc:
        return _fail(result, "FORMAT_ERROR", f"Failed to read submission CSV: {exc}")

    required_cols = ["origin_date", "target", "horizon", "pred_price"]
    missing_cols = [c for c in required_cols if c not in sub.columns]
    if missing_cols:
        return _fail(result, "FORMAT_ERROR", f"Submission missing required columns {missing_cols}; got {list(sub.columns)}")

    if len(sub) != C.EXPECTED_ROWS:
        return _fail(result, "FORMAT_ERROR", f"Expected exactly {C.EXPECTED_ROWS} rows ({C.EXPECTED_ORIGINS} origins x {len(C.OIL_TARGETS)} targets x {C.HORIZON} horizons), got {len(sub)}")

    sub = sub.copy()
    sub["origin_date"] = pd.to_datetime(sub["origin_date"], errors="coerce").dt.strftime("%Y-%m-%d")
    sub["target"] = sub["target"].astype(str).str.strip()
    sub["horizon"] = pd.to_numeric(sub["horizon"], errors="coerce")
    sub["pred_price"] = pd.to_numeric(sub["pred_price"], errors="coerce")

    if sub["origin_date"].isna().any() or sub["horizon"].isna().any():
        return _fail(result, "FORMAT_ERROR", "Submission contains invalid/NaN origin_date or horizon values.")

    sub["horizon"] = sub["horizon"].astype(int)

    if not np.isfinite(sub["pred_price"].to_numpy(dtype=float)).all():
        return _fail(result, "CONTENT_QUALITY_ERROR", "Submission contains NaN or infinite pred_price values.")

    if (sub["pred_price"] <= 0).any():
        return _fail(result, "CONTENT_QUALITY_ERROR", "Submission contains non-positive pred_price values (oil prices must be > 0).")

    if sub["pred_price"].nunique() < 20:
        return _fail(result, "CONTENT_QUALITY_ERROR", f"Submission pred_price looks constant/degenerate (unique values={sub['pred_price'].nunique()}).")

    # 3. Verify exact 1:1 key alignment against fold_table.csv & ground truth df.csv
    df_path = Path(data_dir) / "df.csv"
    fold_path = Path(data_dir) / "fold_table.csv"
    if not df_path.exists() or not fold_path.exists():
        return _fail(result, "SYSTEM_ERROR", f"Reference data files missing in {data_dir} (need df.csv and fold_table.csv)")

    df = pd.read_csv(df_path)
    df["dt"] = pd.to_datetime(df["dt"])
    df = df.sort_values("dt").reset_index(drop=True)
    folds = pd.read_csv(fold_path)
    folds["origin_dt_str"] = pd.to_datetime(folds["origin_dt"]).dt.strftime("%Y-%m-%d")

    truth_rows: list[dict[str, Any]] = []
    for _, frow in folds.iterrows():
        oi = int(frow["origin_idx"])
        odt = str(frow["origin_dt_str"])
        for t in C.OIL_TARGETS:
            origin_price = float(df.loc[oi, t])
            for h in range(1, C.HORIZON + 1):
                actual_price = float(df.loc[oi + h, t])
                truth_rows.append({
                    "origin_date": odt,
                    "target": t,
                    "horizon": h,
                    "origin_price": origin_price,
                    "actual_price": actual_price,
                })
    truth = pd.DataFrame(truth_rows)

    if sub.duplicated(subset=["origin_date", "target", "horizon"]).any():
        return _fail(result, "FORMAT_ERROR", "Submission contains duplicate (origin_date, target, horizon) keys.")

    merged = truth.merge(sub[required_cols], on=["origin_date", "target", "horizon"], how="left")
    if merged["pred_price"].isna().any():
        missing_count = int(merged["pred_price"].isna().sum())
        return _fail(result, "FORMAT_ERROR", f"Submission is missing {missing_count} required (origin_date, target, horizon) predictions.")

    if float((merged["pred_price"] - merged["origin_price"]).abs().max()) < 1e-6:
        return _fail(result, "CONTENT_QUALITY_ERROR", "Submission is identical to persistence (origin_price) everywhere.")

    # Canonical prediction hash for duplicate / seed-revert detection
    ordered_preds = np.round(merged["pred_price"].to_numpy(dtype=np.float64), 5)
    pred_hash = hashlib.sha256(ordered_preds.tobytes()).hexdigest()[:16]

    # 4. Independent Full, Calm, Volatile & Per-Origin metric recomputation
    err = merged["pred_price"] - merged["actual_price"]
    abs_err = err.abs()
    sq_err = err ** 2

    verified_mae = float(abs_err.mean())
    verified_mse = float(sq_err.mean())
    verified_rmse = float(math.sqrt(verified_mse))

    if reported_score is not None and math.isfinite(reported_score):
        diff = abs(float(reported_score) - verified_mae)
        if diff > score_tolerance:
            return _fail(result, "SCORE_MISMATCH", (
                f"Reported Final Validation Score ({reported_score:.6f}) does NOT match "
                f"independently recomputed submission MAE ({verified_mae:.6f}, diff={diff:.6f} > {score_tolerance})."
            ))

    volatile_pairs, _ = _compute_volatile_pairs(df)
    vol_mask = merged.apply(lambda r: (r["origin_date"], r["target"]) in volatile_pairs, axis=1)
    calm_mask = ~vol_mask

    def slice_stats(mask):
        """(MAE, RMSE, sum |e|, sum e^2) over the masked rows."""
        return (float(abs_err[mask].mean()), float(math.sqrt(float(sq_err[mask].mean()))),
                float(abs_err[mask].sum()), float(sq_err[mask].sum()))

    calm_mae, calm_rmse, calm_sum_ae, calm_sum_se = slice_stats(calm_mask)
    vol_mae, vol_rmse, vol_sum_ae, vol_sum_se = slice_stats(vol_mask)

    # Per-volatile-origin diagnostic breakdown
    vol_breakdown: list[dict[str, Any]] = []
    vol_df = merged.loc[vol_mask].copy()
    vol_df["abs_err"] = abs_err[vol_mask]
    vol_df["sq_err"] = sq_err[vol_mask]
    for odt, grp in vol_df.groupby("origin_date"):
        vol_breakdown.append({
            "origin_date": str(odt),
            "rows": int(len(grp)),
            "actual_move": float((grp["actual_price"] - grp["origin_price"]).mean()),
            "pred_move": float((grp["pred_price"] - grp["origin_price"]).mean()),
            "mae": float(grp["abs_err"].mean()),
            "rmse": float(math.sqrt(float(grp["sq_err"].mean()))),
            "sum_se": float(grp["sq_err"].sum()),
        })
    vol_breakdown.sort(key=lambda r: r["sum_se"], reverse=True)

    metrics: dict[str, Any] = {
        "rows": int(len(merged)),
        "mae_all": verified_mae,
        "mse_all": verified_mse,
        "rmse_all": verified_rmse,
        "delta_vs_baseline_mae": verified_mae - C.BASELINE_FULL_MAE,
        "delta_vs_baseline_rmse": verified_rmse - C.BASELINE_FULL_RMSE,
        "calm_rows": int(calm_mask.sum()),
        "calm_mae": calm_mae,
        "calm_rmse": calm_rmse,
        "delta_calm_mae": calm_mae - C.BASELINE_CALM_MAE,
        "delta_calm_sum_ae": calm_sum_ae - _CALM_SUM_AE,
        "delta_calm_sum_se": calm_sum_se - _CALM_SUM_SE,
        "volatile_rows": int(vol_mask.sum()),
        "volatile_origins": int(vol_df["origin_date"].nunique()),
        "volatile_mae": vol_mae,
        "volatile_rmse": vol_rmse,
        "delta_vs_baseline_volatile_mae": vol_mae - C.BASELINE_VOLATILE_MAE,
        "delta_vs_baseline_volatile_rmse": vol_rmse - C.BASELINE_VOLATILE_RMSE,
        "delta_vol_sum_ae": vol_sum_ae - _VOL_SUM_AE,
        "delta_vol_sum_se": vol_sum_se - _VOL_SUM_SE,
        "volatile_origin_breakdown": vol_breakdown,
    }
    for h in range(1, C.HORIZON + 1):
        metrics[f"mae_h{h}"] = float(abs_err[merged["horizon"] == h].mean())
    for t in C.OIL_TARGETS:
        metrics[f"mae_{t}"] = float(abs_err[merged["target"] == t].mean())

    # 5. Non-regression feasibility check (tolerance only for CPU-vs-GPU float32 rounding)
    excess: dict[str, float] = {}
    guardrail_messages: list[str] = []
    for key, label, value, limit in (("rmse_excess", "Full RMSE", verified_rmse, C.BASELINE_FULL_RMSE),
                                     ("vol_mae_excess", "Volatile MAE", vol_mae, C.BASELINE_VOLATILE_MAE),
                                     ("vol_rmse_excess", "Volatile RMSE", vol_rmse, C.BASELINE_VOLATILE_RMSE)):
        excess[key] = max(0.0, value - limit - C.GUARDRAIL_TOL)
        if excess[key] > 0.0:
            guardrail_messages.append(f"{label} exceeded limit: {value:.6f} > {limit:.6f} (+{excess[key]:.6f})")

    feasible = (len(guardrail_messages) == 0) if enforce_guardrails else True
    penalty = (PENALTY_W_RMSE * excess["rmse_excess"] + PENALTY_W_VOL_MAE * excess["vol_mae_excess"]
               + PENALTY_W_VOL_RMSE * excess["vol_rmse_excess"])
    search_score = float(verified_mae + penalty)

    result["execution_valid"] = True
    result["is_valid"] = True
    result["feasible"] = feasible
    result["guardrail_messages"] = guardrail_messages
    result["guardrail_excess"] = {**excess, "penalty": penalty}
    result["search_score"] = search_score
    result["pred_hash"] = pred_hash
    result["metrics"] = metrics
    return result


def format_harf_metrics_summary(
    metrics: dict[str, Any],
    *,
    complexity: dict[str, int] | None = None,
    feasible: bool = True,
    guardrail_messages: list[str] | None = None,
    search_score: float | None = None,
) -> str:
    """Format verified Full + Calm/Volatile P&L + Per-Volatile-Origin diagnostics for agent feedback."""
    feas_tag = "FEASIBLE (ELIGIBLE FOR BEST)" if feasible else "INFEASIBLE NEAR-MISS (NOT eligible for best — fix RMSE/Volatile excess via improve)"
    score_line = f"  Search Score : {search_score:.6f} (Full MAE + guardrail penalty; equals Full MAE when feasible)" if search_score is not None else ""
    parts = [
        f"[VERIFIED HARF METRICS — {feas_tag}]",
        f"  Full MAE   : {metrics['mae_all']:.6f} (vs baseline {C.BASELINE_FULL_MAE:.6f}, delta={metrics['delta_vs_baseline_mae']:+.6f})",
        f"  Full RMSE  : {metrics['rmse_all']:.6f} (vs baseline {C.BASELINE_FULL_RMSE:.6f}, delta={metrics['delta_vs_baseline_rmse']:+.6f}) [HARD MAX: {C.BASELINE_FULL_RMSE:.6f}]",
    ]
    if complexity is not None:
        line = ("  Complexity : stmts={ast_statements}, lines={code_lines}, funcs={num_functions}, "
                "branches={num_branches}, env_switches={num_env_switches}").format(**complexity)
        if complexity["ast_statements"] > 600 or complexity["num_branches"] > 80:
            line += " [COMPLEXITY WARNING: consider pruning redundant gates/diagnostics]"
        parts.append(line)
    if score_line:
        parts.append(score_line)
    parts.extend([
        f"  Calm ({C.CALM_ROWS}): MAE={metrics['calm_mae']:.4f} (delta={metrics['delta_calm_mae']:+.4f}, dSumAE={metrics['delta_calm_sum_ae']:+.1f}) | RMSE={metrics['calm_rmse']:.4f} (dSumSE={metrics['delta_calm_sum_se']:+.0f})",
        f"  Volatile   : MAE={metrics['volatile_mae']:.6f} (delta={metrics['delta_vs_baseline_volatile_mae']:+.6f}, dSumAE={metrics['delta_vol_sum_ae']:+.1f}) [HARD MAX: {C.BASELINE_VOLATILE_MAE:.6f}] | "
        f"RMSE={metrics['volatile_rmse']:.6f} (delta={metrics['delta_vs_baseline_volatile_rmse']:+.6f}, dSumSE={metrics['delta_vol_sum_se']:+.0f}) [HARD MAX: {C.BASELINE_VOLATILE_RMSE:.6f}]",
        f"  By Horizon : h1={metrics.get('mae_h1', float('nan')):.4f} | h2={metrics.get('mae_h2', float('nan')):.4f} | h3={metrics.get('mae_h3', float('nan')):.4f} | h4={metrics.get('mae_h4', float('nan')):.4f}",
        "  By Target  : " + " | ".join(
            f"{short}={metrics.get(f'mae_{t}', float('nan')):.4f}" for t, short in C.TARGET_SHORT.items()
        ),
    ])

    breakdown = metrics.get("volatile_origin_breakdown") or []
    if breakdown:
        parts.append("  Top Volatile Origins (sorted by SE contribution; seed refs: 2026-03-02 pred=+22.30 MAE=14.12, 2026-03-16 pred=+6.36 MAE=47.14):")
        for row in breakdown[:5]:
            parts.append(
                f"    - {row['origin_date']} (n={row['rows']:2d}): actual_move={row['actual_move']:+6.2f}, "
                f"pred_move={row['pred_move']:+6.2f}, MAE={row['mae']:5.2f}, RMSE={row['rmse']:5.2f}"
            )

    if guardrail_messages:
        parts.append("  [GUARDRAIL EXCESS — MUST REDUCE TO 0 FOR FINAL ACCEPTANCE]:")
        for msg in guardrail_messages:
            parts.append(f"    * {msg}")

    return "\n".join(parts)
