"""Deterministic in-process HARF validator (zero HTTP / zero external API).

Cleanly separates:
1. `execution_valid` — AST pure-HARF compliance + one row per (fold origin, target, horizon) + finite positive values
   + score match. The fold table defines the scored period.
2. `feasible` — non-regression against the seed's metrics. Nested validation checks both windows when their
   baselines are available. A valid seed defines the baselines.
3. `search_score` — transfer score for nested validation or Full MAE for legacy splits, plus a guardrail penalty.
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

from engine import nested_oos
from engine.nested_oos import WINDOW_GUARDRAIL_TOL
from engine.validation.hpo_contract import extract_hpo_contract
from harf_runtime import constants as C  # one copy of the task constants, shared with runtime/prompts/monitor

# Fixed penalty weights for the legacy MAE search objective.
PENALTY_W_RMSE = 2.0
PENALTY_W_VOL_MAE = 0.5
PENALTY_W_VOL_RMSE = 0.5
COMPLEXITY_WARN_STMTS = 400
COMPLEXITY_WARN_BRANCHES = 40
COMPLEXITY_MAX_STMTS = 550
COMPLEXITY_MAX_BRANCHES = 60

_WINDOW_METRICS = {
    "mae": "MAE_full", "rmse": "RMSE_full", "calm_mae": "MAE_stable", "vol_mae": "MAE_volatile",
    "vol_rmse": "RMSE_volatile", "l6": "l6", "mean_rank": "mean_rank",
}
_WINDOW_GUARDRAILS = ("rmse", "vol_mae", "vol_rmse", "calm_mae")

_DIFF_MARKER = re.compile(
    r"<{7}|>{7}|^\s*(?:(?:={7}|\|{7})(?:\s|$)|diff --git\s|@@\s+-\d|"
    r"(?:---|\+\+\+)\s+(?:[ab]/|/dev/null)|\*{3} (?:Begin|End) Patch\b)"
)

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
    # no data from outside ./input
    "requests",
    "urllib",
    "http",
    "httpx",
    "aiohttp",
    "socket",
    "ftplib",
    "yfinance",
    "pandas_datareader",
    "importlib",
    "runpy",
    "glob",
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
        stats["num_branches"] += isinstance(node, (ast.If, ast.IfExp, ast.match_case))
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


# Path-escape guard: data reaches a solution only through harf_runtime.load_data(). The sealed evaluation data lies
# in the repository, so a solution must not name a path or read a file itself.
_PATH_TOKENS = ("data14", "harf_task", "fold_table", "df.csv", "/home/", "../", "~/", "myoil", "oil_evolve",
                "HARF_INPUT_DIR")
_ABSOLUTE_PATH = re.compile(r"/(home|mnt|tmp|root|etc|usr|var|data|proc|opt|media)\b")
_FILE_CALLS = {  # bare or attribute calls that read a file
    "open", "read_csv", "read_table", "read_fwf", "read_excel", "read_json", "read_parquet", "read_feather",
    "read_pickle", "read_hdf", "read_sql", "read_text", "read_bytes", "read_stata", "read_orc", "loadtxt",
    "genfromtxt", "fromfile", "memmap", "iterdir", "rglob", "scandir", "listdir", "resolve_input_dir",
}
_FILE_CALLS_QUALIFIED = {"np.load", "numpy.load", "os.walk", "os.chdir", "pickle.load", "joblib.load", "torch.load"}
_DYNAMIC_CALLS = {"eval", "exec", "compile", "__import__"}  # bare names only: DataFrame.eval is fine
_PATH_HINT = ("the only data source is harf_runtime.load_data(); a solution must not open files or name data paths")


def _docstrings(tree: ast.AST) -> set[int]:
    """ids of the constants that are docstrings (or other bare string statements)."""
    return {id(n.value) for n in ast.walk(tree) if isinstance(n, ast.Expr) and isinstance(n.value, ast.Constant)}


def _path_violations(tree: ast.AST) -> list[str]:
    found = []
    ignored = _docstrings(tree)
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in ignored:
            hit = next((tok for tok in _PATH_TOKENS if tok in node.value), None)
            if hit or _ABSOLUTE_PATH.match(node.value):
                found.append(f"Path escape: string {node.value[:60]!r} (line {node.lineno}): {_PATH_HINT}.")
        elif isinstance(node, ast.Call):
            func = node.func
            bare = func.id if isinstance(func, ast.Name) else ""
            attr = func.attr if isinstance(func, ast.Attribute) else ""
            dotted = ast.unparse(func) if attr else bare
            if bare in _FILE_CALLS or attr in _FILE_CALLS or dotted in _FILE_CALLS_QUALIFIED:
                found.append(f"Path escape: file access `{dotted}()` (line {node.lineno}): {_PATH_HINT}.")
            elif bare in _DYNAMIC_CALLS:
                found.append(f"Path escape: dynamic code `{bare}()` (line {node.lineno}) is not allowed.")
        elif (isinstance(node, ast.Attribute) and node.attr == "__file__") or \
                (isinstance(node, ast.Name) and node.id == "__file__"):
            found.append(f"Path escape: `__file__` (line {node.lineno}): {_PATH_HINT}.")
    return found


def _diff_residue_violations(code: str) -> list[str]:
    """Reject raw conflict and patch markers, including those inside string literals."""
    return [f"Diff/patch residue on line {lineno}: remove the conflict or patch marker."
            for lineno, line in enumerate(code.splitlines(), 1) if _DIFF_MARKER.search(line)]


def check_harf_architecture_compliance(code: str, *, require_hpo_contract: bool = True) -> tuple[bool, list[str]]:
    """Static AST check: model logic only (no supervised models, training, ensembling or subprocesses), with data
    loading, Chronos-2 loading/forecasting and the submission left to harf_runtime (`load_data` + `run_origins` +
    `finish`), and (`require_hpo_contract`) the PARAMS + HPO_SPACE contract Stage 2 tunes (hpo_contract.py)."""
    if not code or not code.strip():
        return False, ["Empty code."]

    violations = _diff_residue_violations(code)
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return False, [*violations, f"SyntaxError in candidate code: {exc}"]

    complexity = compute_harf_complexity_stats(code)
    for key, label, limit in (("ast_statements", "AST statements", COMPLEXITY_MAX_STMTS),
                              ("num_branches", "branches", COMPLEXITY_MAX_BRANCHES)):
        if complexity[key] > limit:
            violations.append(f"Anti-bloat limit exceeded: {complexity[key]} {label} (maximum {limit}). "
                              "Prune redundant logic before resubmitting.")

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

    violations += _path_violations(tree)
    if require_hpo_contract:
        violations += [f"PARAMS/HPO_SPACE contract: {v}" for v in extract_hpo_contract(code)[2]]

    return len(violations) == 0, violations


def _compute_volatile_pairs(df: pd.DataFrame, *, boundary_date: str | None = None,
                            strict_confirmed: bool = True) -> tuple[set[tuple[str, str]], dict[str, float]]:
    """Volatile (origin_date, target) pairs from `boundary_date` on, and the per-target thresholds: the 90th
    percentile of |log P(t+4) - log P(t)| before the boundary.

    strict_confirmed=True (default): only returns realized by the boundary, dt[t+4] <= boundary_date (default
    VAL_FIRST_EVAL = the first evaluation origin), so the threshold uses nothing from after it.
    strict_confirmed=False: the official definition dt[t] < boundary_date (default EVAL_START), whose last three
    returns end after the boundary; the sealed evaluation checks both give the same pairs.
    """
    if boundary_date is None:
        boundary_date = C.VAL_FIRST_EVAL if strict_confirmed else C.EVAL_START
    boundary_date = str(boundary_date)[:10]
    df_sorted = df.sort_values("dt").reset_index(drop=True)
    dates = pd.to_datetime(df_sorted["dt"]).dt.strftime("%Y-%m-%d").to_numpy()
    start, end = dates[:-C.HORIZON], dates[C.HORIZON:]
    before = (end <= boundary_date) if strict_confirmed else (start < boundary_date)
    if not before.any():
        raise ValueError(f"no returns before {boundary_date} to compute the volatile thresholds from")

    volatile_pairs: set[tuple[str, str]] = set()
    thresholds: dict[str, float] = {}
    for t in C.OIL_TARGETS:
        logs = np.log(np.maximum(df_sorted[t].to_numpy(dtype=float), 1e-12))
        moves = np.abs(logs[C.HORIZON:] - logs[:-C.HORIZON])
        thresholds[t] = float(np.quantile(moves[before], 0.90))
        volatile_pairs |= {(str(dt), t) for dt in start[(start >= boundary_date) & (moves > thresholds[t])]}
    return volatile_pairs, thresholds


def first_origin(folds: pd.DataFrame) -> str:
    """The default volatile boundary of a fold table: thresholds only use returns realized by its first origin."""
    return str(pd.to_datetime(folds["origin_dt"]).min().date())


def build_truth(df: pd.DataFrame, folds: pd.DataFrame) -> pd.DataFrame:
    """origin_date, target, horizon, origin_price, actual_price for every fold origin (df sorted by dt)."""
    dates = pd.to_datetime(folds["origin_dt"]).dt.strftime("%Y-%m-%d")
    rows = [{"origin_date": odt, "target": t, "horizon": h,
             "origin_price": float(df.loc[oi, t]), "actual_price": float(df.loc[oi + h, t])}
            for oi, odt in zip(folds["origin_idx"].astype(int), dates)
            for t in C.OIL_TARGETS for h in range(1, C.HORIZON + 1)]
    return pd.DataFrame(rows)


def _fail(result: dict[str, Any], category: str, message: str) -> dict[str, Any]:
    result["error_category"] = category
    result["error"] = message
    return result


def _load_seed_predictions(path: Path, grid: pd.DataFrame) -> np.ndarray:
    seed = pd.read_csv(path)
    seed["origin_date"] = pd.to_datetime(seed["origin_date"]).dt.strftime("%Y-%m-%d")
    seed["target"] = seed["target"].astype(str).str.strip()
    seed["horizon"] = pd.to_numeric(seed["horizon"])
    seed = seed.set_index(nested_oos.KEY)
    if len(seed) != len(grid) or not seed.index.is_unique:
        raise ValueError(f"Expected {len(grid)} unique seed predictions.")
    pred = seed["pred_price"].reindex(grid.index).to_numpy(dtype=float)
    if not (np.isfinite(pred) & (pred > 0)).all():
        raise ValueError("Seed predictions must match the grid and contain finite, positive prices.")
    return pred


def validate_harf_submission(
    *,
    submission_path: Path,
    data_dir: Path,
    reported_score: float | None = None,
    code: str | None = None,
    score_tolerance: float = 1e-4,
    enforce_guardrails: bool = True,
    baseline_metrics: dict[str, float] | None = None,
    boundary_date: str | None = None,
    require_hpo_contract: bool = True,
    seed_submission_path: Path | None = None,
    seed_pred: np.ndarray | None = None,
) -> dict[str, Any]:
    """Validate HARF submission with clean separation of execution_valid, feasible, and search_score.

    `baseline_metrics`: the seed node's metrics (mae_all, rmse_all, calm_mae, calm_rmse, volatile_mae,
    volatile_rmse) on the same origins; None = this is the seed, which defines the guardrails.
    `boundary_date`: volatile-threshold boundary for legacy splits (default: the fold table's first origin).
    For nested validation, `seed_pred` is aligned to the grid. If omitted, read `seed_submission_path`
    when supplied or use the current submission as the seed.
    """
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
        arch_ok, arch_violations = check_harf_architecture_compliance(
            code, require_hpo_contract=require_hpo_contract)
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

    df_path = Path(data_dir) / "df.csv"
    fold_path = Path(data_dir) / "fold_table.csv"
    if not df_path.exists() or not fold_path.exists():
        return _fail(result, "SYSTEM_ERROR", f"Reference data files missing in {data_dir} (need df.csv and fold_table.csv)")
    folds = pd.read_csv(fold_path)
    is_val260 = (len(folds) == C.VAL260_ORIGINS
                 and str(folds["origin_dt"].iloc[0])[:10] == C.VAL260_START
                 and str(folds["origin_dt"].iloc[-1])[:10] == C.VAL260_END)
    expected_rows = len(folds) * len(C.OIL_TARGETS) * C.HORIZON
    if len(sub) != expected_rows:
        return _fail(result, "FORMAT_ERROR", f"Expected exactly {expected_rows} rows ({len(folds)} origins x {len(C.OIL_TARGETS)} targets x {C.HORIZON} horizons), got {len(sub)}")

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
    df = pd.read_csv(df_path)
    df["dt"] = pd.to_datetime(df["dt"])
    df = df.sort_values("dt").reset_index(drop=True)
    grid = None
    if is_val260:
        try:
            grid = nested_oos.build_val260_grid(df, folds)
        except ValueError as exc:
            return _fail(result, "SYSTEM_ERROR", f"Invalid nested validation data: {exc}")
        truth = grid.reset_index()[[*nested_oos.KEY, "origin_price", "actual"]].rename(
            columns={"actual": "actual_price"})
    else:
        truth = build_truth(df, folds)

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

    nested = None
    if grid is not None:
        indexed = merged.set_index(nested_oos.KEY)
        cand_pred = indexed["pred_price"].reindex(grid.index).to_numpy(dtype=float)
        try:
            if seed_pred is None and seed_submission_path is not None:
                seed_pred = _load_seed_predictions(seed_submission_path, grid)
            if seed_pred is not None:
                seed_pred = np.asarray(seed_pred, dtype=float)
                if not (np.isfinite(seed_pred) & (seed_pred > 0)).all():
                    raise ValueError("Seed predictions must contain finite, positive prices.")
            nested = nested_oos.evaluate_nested_transfer(cand_pred, grid, seed_pred=seed_pred, df=df, folds=folds)
        except (OSError, ValueError, KeyError) as exc:
            return _fail(result, "SYSTEM_ERROR", f"Could not score nested validation: {exc}")
        vol_mask = pd.Series(grid["volatile"].reindex(indexed.index).to_numpy(), index=merged.index)
    else:
        volatile_pairs, _ = _compute_volatile_pairs(df, boundary_date=boundary_date or first_origin(folds))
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
        "origins": int(len(folds)),
        "mae_all": verified_mae,
        "mse_all": verified_mse,
        "rmse_all": verified_rmse,
        "calm_rows": int(calm_mask.sum()),
        "calm_mae": calm_mae,
        "calm_rmse": calm_rmse,
        "volatile_rows": int(vol_mask.sum()),
        "volatile_origins": int(vol_df["origin_date"].nunique()),
        "volatile_mae": vol_mae,
        "volatile_rmse": vol_rmse,
        "volatile_origin_breakdown": vol_breakdown,
    }
    if nested is not None:
        metrics["nested_transfer"] = nested
        for key in ("transfer_score", "oos_l6", "oos_mean_rank", "l6_degradation", "rank_degradation",
                    "window_rank_gap", "worst_block_l6"):
            metrics[key] = nested[key]
        for window in ("pre208", "val52"):
            for suffix, key in _WINDOW_METRICS.items():
                metrics[f"{window}_{suffix}"] = nested["windows"][window][key]

    base = baseline_metrics
    pooled_keys = ("mae_all", "rmse_all", "calm_mae", "calm_rmse", "volatile_mae", "volatile_rmse")
    if base is not None and (nested is None or all(key in base for key in pooled_keys)):
        metrics |= {
            "delta_vs_baseline_mae": verified_mae - base["mae_all"],
            "delta_vs_baseline_rmse": verified_rmse - base["rmse_all"],
            "delta_calm_mae": calm_mae - base["calm_mae"],
            "delta_calm_sum_ae": calm_sum_ae - base["calm_mae"] * metrics["calm_rows"],
            "delta_calm_sum_se": calm_sum_se - base["calm_rmse"] ** 2 * metrics["calm_rows"],
            "delta_vs_baseline_volatile_mae": vol_mae - base["volatile_mae"],
            "delta_vs_baseline_volatile_rmse": vol_rmse - base["volatile_rmse"],
            "delta_vol_sum_ae": vol_sum_ae - base["volatile_mae"] * metrics["volatile_rows"],
            "delta_vol_sum_se": vol_sum_se - base["volatile_rmse"] ** 2 * metrics["volatile_rows"],
        }
    for h in range(1, C.HORIZON + 1):
        metrics[f"mae_h{h}"] = float(abs_err[merged["horizon"] == h].mean())
    for t in C.OIL_TARGETS:
        metrics[f"mae_{t}"] = float(abs_err[merged["target"] == t].mean())

    # 5. Non-regression feasibility check
    excess: dict[str, float] = {}
    guardrail_messages: list[str] = []
    window_limits = [(f"{window}_{suffix}", f"{window} {_WINDOW_METRICS[suffix]}")
                     for window in ("pre208", "val52") for suffix in _WINDOW_GUARDRAILS
                     if nested is not None and base is not None and f"{window}_{suffix}" in base]
    if window_limits:
        for name, label in window_limits:
            value, baseline = metrics[name], base[name]
            if value is None or baseline is None or not math.isfinite(baseline):
                continue
            limit = WINDOW_GUARDRAIL_TOL * baseline
            key = f"{name}_excess"
            excess[key] = nested_oos.relative_excess(value, baseline, limit)
            if excess[key] > 0.0:
                guardrail_messages.append(f"{label} exceeded limit: {value:.6f} > {limit:.6f}")
        penalty = nested_oos.SOFT_PENALTY_WEIGHT * sum(excess.values())
    else:
        pooled_limits = (("rmse_excess", "Full RMSE", verified_rmse, "rmse_all"),
                         ("vol_mae_excess", "Volatile MAE", vol_mae, "volatile_mae"),
                         ("vol_rmse_excess", "Volatile RMSE", vol_rmse, "volatile_rmse"))
        for key, label, value, name in pooled_limits:
            baseline = base[name] if base is not None else math.inf
            excess[key] = max(0.0, value - baseline - C.GUARDRAIL_TOL)
            if excess[key] > 0.0:
                guardrail_messages.append(f"{label} exceeded limit: {value:.6f} > {baseline:.6f} (+{excess[key]:.6f})")
        if nested is None:
            penalty = (PENALTY_W_RMSE * excess["rmse_excess"] + PENALTY_W_VOL_MAE * excess["vol_mae_excess"]
                       + PENALTY_W_VOL_RMSE * excess["vol_rmse_excess"])
        else:
            penalty = nested_oos.SOFT_PENALTY_WEIGHT * sum(
                nested_oos.relative_excess(value, base[name], base[name] + C.GUARDRAIL_TOL)
                for _, _, value, name in pooled_limits if base is not None)

    feasible = (len(guardrail_messages) == 0) if enforce_guardrails else True
    search_score = float((nested["transfer_score"] if nested is not None else verified_mae) + penalty)

    result["execution_valid"] = True
    result["is_valid"] = True
    result["feasible"] = feasible
    result["guardrail_messages"] = guardrail_messages
    result["guardrail_excess"] = {**excess, "penalty": penalty}
    result["search_score"] = search_score
    result["pred_hash"] = pred_hash
    result["metrics"] = metrics
    return result


def _complexity_line(complexity: dict[str, int], warn_stmts: int, warn_branches: int) -> str:
    line = ("  Complexity : stmts={ast_statements}, lines={code_lines}, funcs={num_functions}, "
            "branches={num_branches}, env_switches={num_env_switches}").format(**complexity)
    if complexity["ast_statements"] > warn_stmts or complexity["num_branches"] > warn_branches:
        line += " [COMPLEXITY WARNING: consider pruning redundant gates/diagnostics]"
    return line


def _nested_summary(nested: dict[str, Any]) -> list[str]:
    def number(value: float | None) -> str:
        return "n/a" if value is None else f"{value:.4f}"

    lines = [
        f"  Transfer Score {nested['transfer_score']:.6f} | OOS L6 {nested['oos_l6']:.4f} | "
        f"OOS Mean Rank {nested['oos_mean_rank']:.4f}",
        f"  IS->OOS Rank Drop {nested['rank_degradation']:.4f} | "
        f"pre208 vs val52 Rank Gap {nested['window_rank_gap']:.4f}",
        "  5-Block Scores",
        "    Block | MAE | Vol MAE | Stb MAE | L6 | MeanRank",
    ]
    for block in nested_oos.BLOCKS:
        scores = nested["blocks"][block]
        columns = ("MAE_full", "MAE_volatile", "MAE_stable", "l6", "mean_rank")
        lines.append(f"    {block} | " + " | ".join(number(scores[key]) for key in columns))
    lines.extend([
        "  3-Fold Nested OOS",
        "    Fold | IS Rank -> OOS Rank | ΔRank | IS L6 -> OOS L6",
    ])
    for fold, _, _ in nested_oos.FOLDS:
        stats = nested["folds"][fold]
        lines.append(f"    {fold} | {stats['is_mean_rank']:.4f} -> {stats['oos_mean_rank']:.4f} | "
                     f"{stats['rank_degradation']:.4f} | {stats['is_l6']:.4f} -> {stats['oos_l6']:.4f}")
    lines.extend(["  pre208 vs val52", "    Metric | pre208 | val52"])
    for key in nested_oos.L6_KEYS:
        lines.append(f"    {key} | {number(nested['windows']['pre208'][key])} | "
                     f"{number(nested['windows']['val52'][key])}")
    return lines


def format_harf_metrics_summary(
    metrics: dict[str, Any],
    *,
    complexity: dict[str, int] | None = None,
    feasible: bool = True,
    guardrail_messages: list[str] | None = None,
    search_score: float | None = None,
    baseline_metrics: dict[str, float] | None = None,
) -> str:
    """Format verified metrics and guardrails for the submission's validation period."""
    base = baseline_metrics
    feas_tag = "FEASIBLE (ELIGIBLE FOR BEST)" if feasible else "INFEASIBLE NEAR-MISS (NOT eligible for best — fix RMSE/Volatile excess via improve)"
    header = f"[VERIFIED HARF METRICS — {feas_tag}]"
    if metrics.get("nested_transfer") is not None:
        parts = [header, *_nested_summary(metrics["nested_transfer"])]
        if complexity is not None:
            parts.append(_complexity_line(complexity, COMPLEXITY_WARN_STMTS, COMPLEXITY_WARN_BRANCHES))
        if search_score is not None:
            parts.append(f"  Search Score {search_score:.6f} (transfer score + guardrail penalty)")
        if guardrail_messages:
            parts.append("  [GUARDRAIL EXCESS — MUST REDUCE TO 0 FOR FINAL ACCEPTANCE]")
            parts.extend(f"    * {msg}" for msg in guardrail_messages)
        return "\n".join(parts)

    def versus(key: str, value: float, limit: bool = False) -> str:
        if base is None:
            return "(seed: this value is the baseline)"
        tail = f" [HARD MAX: {base[key]:.6f}]" if limit else ""
        return f"(vs seed {base[key]:.6f}, delta={value - base[key]:+.6f}){tail}"

    def sums(ae: str, se: str) -> tuple[str, str]:
        return ("", "") if base is None else (f", dSumAE={metrics[ae]:+.1f}", f", dSumSE={metrics[se]:+.0f}")

    parts = [
        header,
        f"  Full MAE   : {metrics['mae_all']:.6f} {versus('mae_all', metrics['mae_all'])}",
        f"  Full RMSE  : {metrics['rmse_all']:.6f} {versus('rmse_all', metrics['rmse_all'], limit=True)}",
    ]
    if complexity is not None:
        parts.append(_complexity_line(complexity, 600, 80))
    if search_score is not None:
        parts.append(f"  Search Score : {search_score:.6f} (Full MAE + guardrail penalty; equals Full MAE when feasible)")
    calm_ae, calm_se = sums("delta_calm_sum_ae", "delta_calm_sum_se")
    vol_ae, vol_se = sums("delta_vol_sum_ae", "delta_vol_sum_se")
    parts.extend([
        f"  Calm ({metrics['calm_rows']}): MAE={metrics['calm_mae']:.4f} {versus('calm_mae', metrics['calm_mae'])}{calm_ae} | "
        f"RMSE={metrics['calm_rmse']:.4f}{calm_se}",
        f"  Volatile   : MAE={metrics['volatile_mae']:.6f} {versus('volatile_mae', metrics['volatile_mae'], limit=True)}{vol_ae} | "
        f"RMSE={metrics['volatile_rmse']:.6f} {versus('volatile_rmse', metrics['volatile_rmse'], limit=True)}{vol_se}",
        f"  By Horizon : h1={metrics.get('mae_h1', float('nan')):.4f} | h2={metrics.get('mae_h2', float('nan')):.4f} | h3={metrics.get('mae_h3', float('nan')):.4f} | h4={metrics.get('mae_h4', float('nan')):.4f}",
        "  By Target  : " + " | ".join(
            f"{short}={metrics.get(f'mae_{t}', float('nan')):.4f}" for t, short in C.TARGET_SHORT.items()
        ),
    ])

    breakdown = metrics.get("volatile_origin_breakdown") or []
    if breakdown:
        parts.append(f"  Top Volatile Validation Origins (of {metrics['volatile_origins']}, sorted by SE contribution):")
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
