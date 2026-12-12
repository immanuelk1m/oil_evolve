"""Stages 3 and 4 of the fair pipeline: open the sealed evaluation period once for the frozen solution + tuned PARAMS,
audit the result and add it to the HARF leaderboard (myoil/harf/out/harf_hpo/leaderboard.csv).

    python -m hpo.sealed_eval --run-dir runs/<exp_name>                                  # evaluate and audit
    python -m hpo.sealed_eval --run-dir runs/<exp_name> --leaderboard-path <csv>         # ... and publish there

<run>/eval/ gets seal_lock.json (what the seal was opened for: any other candidate is refused), final/f_a and f_b (two
runs that must give the same bytes), metrics.json, subperiod_metrics.csv, yearly_metrics.csv, bootstrap_ci.csv,
bootstrap_without_vol10.csv, seed_wins.csv, fairness_audit.json and REPORT.md.
"""

from __future__ import annotations

import argparse
import datetime
import json
import logging
import math
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from omegaconf import OmegaConf

ML = Path(__file__).resolve().parents[1]
if str(ML) not in sys.path:
    sys.path.insert(0, str(ML))

from engine.splits import MANIFEST  # noqa: E402
from engine.validation.harf_validator import _compute_volatile_pairs, validate_harf_submission  # noqa: E402
from engine.validation.hpo_contract import render_with_params  # noqa: E402
from harf_runtime import constants as C  # noqa: E402
from hpo.auto_hpo import SMOKE_MARKER  # noqa: E402
from hpo.solution_run import (  # noqa: E402
    KEYS, Runner, load_truth, read_submission, sha256, truncation_check, write_json,
)

logger = logging.getLogger("MLEvolve")

REAL_LEADERBOARD = Path("/home/t-lab01/myoil/harf/out/harf_hpo/leaderboard.csv")
MYOIL_OUT = Path("/home/t-lab01/myoil/harf/out")
MEASURES = ("MAE_full", "MSE_full", "MAE_volatile", "MSE_volatile", "MAE_stable", "MSE_stable")
DL_MODELS, DL_SEEDS = ("GRU", "iTransformer", "TimeXer"), range(1, 11)
BLOCKS, DRAWS, BOOT_SEED = (4, 8, 12), 50_000, 0
ROWS_PER_ORIGIN = len(C.OIL_TARGETS) * C.HORIZON
OURS = "HARF evolve"


class SealError(RuntimeError):
    """The sealed evaluation was already opened for something else."""


# --------------------------------------------------------------------------- the seal

def open_seal(path: Path, identity: dict[str, str], extra: dict | None = None) -> dict:
    """Create the one-shot lock for `identity`, or check that the existing one is for the same; returns the lock."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lock = {**identity, "opened_at": datetime.datetime.now().isoformat(timespec="seconds"), **(extra or {})}
    try:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o444)
    except FileExistsError:
        saved = json.loads(path.read_text(encoding="utf-8"))
        differ = [k for k, v in identity.items() if saved.get(k) != v]
        if differ:
            raise SealError(f"{path}: the sealed evaluation was already opened on {saved.get('opened_at')} for another "
                            f"candidate (different {', '.join(differ)}). One run gets one evaluation.") from None
        return saved
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(lock, f, indent=1)
    return lock


# --------------------------------------------------------------------------- scoring

def score_row(error: np.ndarray, volatile: np.ndarray) -> dict[str, float]:
    """The leaderboard's six measures. error: (rows,) or (seeds, rows): seeds' losses are averaged."""
    error = np.atleast_2d(error)
    out = {}
    for name, mask in (("full", np.ones(len(volatile), bool)), ("volatile", volatile), ("stable", ~volatile)):
        out[f"MAE_{name}"] = float(np.abs(error[:, mask]).mean()) if mask.any() else math.nan
        out[f"MSE_{name}"] = float((error[:, mask] ** 2).mean()) if mask.any() else math.nan
    return {m: out[m] for m in MEASURES}


def detail(error: np.ndarray, truth: pd.DataFrame, volatile: np.ndarray) -> dict[str, float]:
    """Everything else worth reporting for our own predictions."""
    err, actual = error, truth["actual_price"].to_numpy(float)
    out = {f"RMSE_{n}": math.sqrt(float((err[m] ** 2).mean()))
           for n, m in (("full", np.ones(len(err), bool)), ("volatile", volatile), ("stable", ~volatile))}
    out["MAPE_full"] = float((np.abs(err) / np.abs(actual)).mean() * 100)
    for h in range(1, C.HORIZON + 1):
        out[f"MAE_h{h}"] = float(np.abs(err[(truth["horizon"] == h).to_numpy()]).mean())
    for t, short in C.TARGET_SHORT.items():
        out[f"MAE_{short}"] = float(np.abs(err[(truth["target"] == t).to_numpy()]).mean())
    return out


def errors_of(predictions: pd.DataFrame, truth: pd.DataFrame) -> np.ndarray:
    """pred - actual in the truth's row order; raises unless every truth row has one finite prediction."""
    merged = truth.merge(predictions[[*KEYS, "pred_price"]], on=KEYS, how="left", validate="one_to_one")
    err = (merged["pred_price"] - merged["actual_price"]).to_numpy(float)
    if not np.isfinite(err).all():
        raise ValueError(f"{int((~np.isfinite(err)).sum())} evaluation rows have no prediction")
    return err


def volatile_flags(data: pd.DataFrame, truth: pd.DataFrame) -> tuple[np.ndarray, dict]:
    """(official volatile rows, cross-check with the strictly causal thresholds). The leaderboard uses the official
    definition: returns that start before 2023-01-01. Its last three end after the first evaluation origin, so the
    check recomputes the thresholds from returns realized by then."""
    origins = set(truth["origin_date"])
    sets = {}
    for name, strict in (("official", False), ("strict", True)):
        pairs, thresholds = _compute_volatile_pairs(data, strict_confirmed=strict)
        sets[name] = {p for p in pairs if p[0] in origins}, thresholds
    official, strict = sets["official"][0], sets["strict"][0]
    flags = np.array([(o, t) in official for o, t in zip(truth["origin_date"], truth["target"])])
    return flags, {"identical": official == strict, "pairs": len(official), "rows": int(flags.sum()),
                   "origins": sorted({o for o, _ in official}),
                   "only_official": sorted(map(list, official - strict)),
                   "only_strict": sorted(map(list, strict - official)),
                   "thresholds_official": sets["official"][1], "thresholds_strict": sets["strict"][1]}


# --------------------------------------------------------------------------- baselines

def load_baselines(myoil_out: Path, truth: pd.DataFrame) -> tuple[dict[str, np.ndarray], list[str]]:
    """{model: errors (seeds, rows)} of the leaderboard's baselines; missing or unusable files are skipped and
    listed as warnings."""
    files = {m: [myoil_out / f"baseline_hpo_v3/final/f_{m}_seed{s}/predictions.csv" for s in DL_SEEDS]
             for m in DL_MODELS}
    files |= {m: [myoil_out / f"stat_baselines/{m}_submission.csv"] for m in ("AutoARIMA", "AutoETS")}
    # two different tunings of HARF: the first is the leaderboard's row, the second an earlier, weaker one
    files["HARF tuned (wide search)"] = [myoil_out / "baseline_hpo_es/final/f_HARF_seed1/predictions.csv"]
    files["HARF tuned (f_HARF_a)"] = [myoil_out / "harf_hpo/final/f_HARF_a/predictions.csv"]
    found, warnings = {}, []
    for model, paths in files.items():
        errors = []
        for path in paths:
            if not path.is_file():
                warnings.append(f"{model}: {path} is missing")
                continue
            try:
                p = read_submission(path)
                err = errors_of(p, truth)
                if "actual_price" in p:
                    merged = truth.merge(p[[*KEYS, "actual_price"]], on=KEYS, suffixes=("", "_theirs"))
                    gap = float((merged["actual_price"] - merged["actual_price_theirs"]).abs().max())
                    if gap > 1e-6:
                        raise ValueError(f"its actual prices differ by up to {gap:g}")
                errors.append(err)
            except (ValueError, KeyError, pd.errors.MergeError) as exc:
                warnings.append(f"{model}: {path} skipped ({exc})")
        if errors:
            found[model] = np.array(errors)
    for w in warnings:
        logger.warning("[sealed] baseline %s", w)
    return found, warnings


# --------------------------------------------------------------------------- uncertainty

def paired_bootstrap(ours: np.ndarray, baselines: dict[str, np.ndarray], volatile: np.ndarray,
                     blocks=BLOCKS, draws: int = DRAWS, seed: int = BOOT_SEED) -> pd.DataFrame:
    """95% CI of (baseline loss - our loss), > 0 = ours is better. Circular moving-block bootstrap over origins: an
    origin keeps its 16 rows and its pairing; a baseline's seeds are averaged first. `ours`: (rows,) errors."""
    n = len(ours) // ROWS_PER_ORIGIN
    regimes = {"full": np.ones(len(ours), bool), "volatile": volatile, "stable": ~volatile}
    regimes = {k: m for k, m in regimes.items() if m.any()}
    # one column per comparison: sum of loss differences per origin; per regime: rows per origin
    columns, sums = [], []
    for model, errors in baselines.items():
        for metric, loss in (("MAE", np.abs), ("MSE", np.square)):
            diff = loss(errors).mean(axis=0) - loss(ours)
            for regime, mask in regimes.items():
                columns.append((model, f"{metric}_{regime}", regime, float(diff[mask].mean())))
                sums.append(np.where(mask, diff, 0.0).reshape(n, -1).sum(axis=1))
    if not columns:
        return pd.DataFrame(columns=["model", "metric", "block_weeks", "delta", "ci_low", "ci_high",
                                     "p_not_better", "valid_draws"])
    counts = {k: m.reshape(n, -1).sum(axis=1) for k, m in regimes.items()}
    out = []
    for length in blocks:
        rng = np.random.default_rng(seed)
        starts = rng.integers(0, n, size=(draws, math.ceil(n / length)))
        index = ((starts[:, :, None] + np.arange(length)) % n).reshape(draws, -1)[:, :n]
        rows = {k: c[index].sum(axis=1) for k, c in counts.items()}
        for (model, metric, regime, delta), per_origin in zip(columns, sums):
            valid = rows[regime] > 0
            means = per_origin[index].sum(axis=1)[valid] / rows[regime][valid]
            low, high = np.quantile(means, [0.025, 0.975])
            out.append({"model": model, "metric": metric, "block_weeks": length, "delta": delta,
                        "ci_low": float(low), "ci_high": float(high),
                        "p_not_better": float((means <= 0).mean()), "valid_draws": int(valid.sum())})
    return pd.DataFrame(out)


def seed_wins(ours: np.ndarray, baselines: dict[str, np.ndarray], volatile: np.ndarray) -> pd.DataFrame:
    """For each baseline: how many of its seeds ours beats, per measure."""
    mine, out = score_row(ours, volatile), []
    for model, errors in baselines.items():
        per_seed = [score_row(e, volatile) for e in errors]
        for m in MEASURES:
            values = np.array([s[m] for s in per_seed])
            out.append({"model": model, "metric": m, "ours": mine[m], "baseline_mean": float(values.mean()),
                        "baseline_min": float(values.min()), "baseline_max": float(values.max()),
                        "seeds": len(values), "ours_wins": int((values > mine[m]).sum())})
    return pd.DataFrame(out)


def subperiods(errors: dict[str, np.ndarray], truth: pd.DataFrame, volatile: np.ndarray) -> pd.DataFrame:
    """The six measures before and after Chronos-2's release: the origins after it cannot have been in pretraining."""
    after = (truth["origin_date"] >= C.CHRONOS_RELEASE_CUTOFF).to_numpy()
    out = []
    for label, mask in ((f"before {C.CHRONOS_RELEASE_CUTOFF}", ~after), (f"from {C.CHRONOS_RELEASE_CUTOFF}", after)):
        dates = truth.loc[mask, "origin_date"]
        for model, err in errors.items():
            out.append({"period": label, "first_origin": dates.min(), "last_origin": dates.max(),
                        "origins": int(dates.nunique()), "volatile_rows": int(volatile[mask].sum()), "model": model,
                        **score_row(np.atleast_2d(err)[:, mask], volatile[mask])})
    return pd.DataFrame(out)


def yearly(errors: dict[str, np.ndarray], truth: pd.DataFrame, volatile: np.ndarray) -> pd.DataFrame:
    """The six measures per calendar year of the origin, each model next to ours: is our result concentrated in one
    stretch? `MAE_gain` = the model's Full MAE - ours (> 0: ours is better); `gain_part` = that year's part of the
    whole Full-MAE gain, in MAE (the parts of one model add up to its gain over all origins)."""
    years = truth["origin_date"].astype(str).str[:4].to_numpy()
    loss = {m: np.abs(np.atleast_2d(e)).mean(axis=0) for m, e in errors.items()}
    out = []
    for year in sorted(set(years)):
        mask = years == year
        for model, err in errors.items():
            row = {"year": year, "origins": int(truth.loc[mask, "origin_date"].nunique()),
                   "volatile_rows": int(volatile[mask].sum()), "model": model,
                   **score_row(np.atleast_2d(err)[:, mask], volatile[mask])}
            if OURS in loss and model != OURS:
                gap = loss[model] - loss[OURS]
                row["MAE_gain"] = float(gap[mask].mean())
                row["gain_part"] = float(gap[mask].sum() / len(gap))
            out.append(row)
    return pd.DataFrame(out).reindex(columns=["year", "origins", "volatile_rows", "model", *MEASURES, "MAE_gain",
                                              "gain_part"])


# --------------------------------------------------------------------------- Stage 3

def spot_check_origins(truth: pd.DataFrame, volatile: np.ndarray, full: bool) -> list[str]:
    """First and last origin and the biggest realized move (every origin when `full`)."""
    origins = list(dict.fromkeys(truth["origin_date"]))
    if full:
        return origins
    last_h = truth[truth["horizon"] == C.HORIZON]
    move = np.abs(np.log(last_h["actual_price"] / last_h["origin_price"]))
    biggest = last_h.assign(move=move).groupby("origin_date")["move"].max().sort_values(ascending=False)
    middle = [o for o in biggest.index if o not in (origins[0], origins[-1])][:1]
    return sorted({origins[0], origins[-1], *middle})


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def _split_manifest(run_dir: Path) -> Path:
    splits = run_dir / "splits"
    nested = splits / "val260" / MANIFEST
    return nested if nested.is_file() else splits / "val52" / MANIFEST


def evaluate(run_dir: Path, source_data_dir: Path, myoil_out: Path = MYOIL_OUT, *, spot_check: bool = True,
             full_causal_audit: bool = False, timeout: float = 1800, slots: int = 2) -> dict:
    """Stage 3. Returns metrics.json's content. Raises before writing any result when the two runs differ, the
    submission is invalid or a prediction depends on data after its origin."""
    run_dir, data_dir = Path(run_dir).resolve(), Path(source_data_dir).resolve()
    hpo, out = run_dir / "hpo", run_dir / "eval"
    best = _read_json(hpo / "hpo_best.json")
    source = hpo / "source_solution.py"
    if not best or not source.is_file():
        raise RuntimeError(f"{hpo}: no finished HPO to evaluate")
    if best["source_sha256"] != sha256(source):
        raise RuntimeError(f"{hpo}: hpo_best.json belongs to another solution than source_solution.py")
    df, folds = data_dir / "df.csv", data_dir / "fold_table.csv"
    manifest = _split_manifest(run_dir)
    split = _read_json(manifest)
    if split.get("source_df_sha256") != sha256(df) or split.get("source_fold_table_sha256") != sha256(folds):
        raise RuntimeError(f"{data_dir}: does not match the source of this run's {manifest.parent.name} split")
    table = pd.read_csv(folds)
    if len(table) != C.EVAL168_ORIGINS or str(table["origin_dt"].iloc[0])[:10] != C.VAL_FIRST_EVAL:
        raise RuntimeError(f"{folds}: not the {C.EVAL168_ORIGINS} evaluation origins")

    code = render_with_params(source.read_text(encoding="utf-8"), best["params"])
    identity = {"source_sha256": sha256(source),
                "best_params_sha256": sha256(json.dumps(best["params"], sort_keys=True)),
                "eval_data_sha256": sha256(sha256(df) + sha256(folds))}
    lock = open_seal(out / "seal_lock.json", identity, {"run": run_dir.name, "params": best["params"]})

    # two complete runs, which must agree byte for byte
    runner = Runner(slots, timeout)
    results = {}
    for name in ("f_a", "f_b"):
        results[name] = runner.run(out / "final" / name, code, df, folds)
        if results[name] is None:
            raise RuntimeError(f"the sealed run failed (see {out}/final/{name}/log.txt)")
    submission = out / "final" / "f_a" / "submission.csv"
    if sha256(submission) != sha256(out / "final" / "f_b" / "submission.csv"):
        raise RuntimeError(f"{out}/final: f_a and f_b differ, the solution is not deterministic")
    check = validate_harf_submission(submission_path=submission, data_dir=data_dir, code=code,
                                     baseline_metrics=C.EVAL168_LEGACY_BASELINE)
    if not check["execution_valid"]:
        raise RuntimeError(f"the sealed submission is invalid: {check['error_category']}: {check['error']}")

    truth = load_truth(df, folds)
    data = pd.read_csv(df)
    volatile, crosscheck = volatile_flags(data, truth)
    causal = None
    if spot_check or full_causal_audit:
        origins = spot_check_origins(truth, volatile, full_causal_audit)
        causal = truncation_check(runner, out / "causal", code, df, folds, submission, origins)
        write_json(out / "causal_check.json", causal)
        if not causal["ok"]:
            raise RuntimeError(f"a prediction depends on data after its origin: {causal['origins']}")

    ours = errors_of(read_submission(submission), truth)
    baselines, warnings = load_baselines(Path(myoil_out), truth)
    result = {
        "run": run_dir.name, "rows": len(truth), "origins": int(truth["origin_date"].nunique()),
        "submission_sha256": sha256(submission), "metrics": score_row(ours, volatile),
        "detail": detail(ours, truth, volatile), "feasible": bool(check["feasible"]),
        "guardrail_messages": check["guardrail_messages"], "volatile_crosscheck": crosscheck,
        "deterministic": True, "causal_spot_check": causal, "seal": lock, "baseline_warnings": warnings,
        "baselines": {m: {**score_row(e, volatile), "seeds": len(e)} for m, e in baselines.items()},
    }
    write_json(out / "metrics.json", result)

    sub = subperiods({OURS: ours, **baselines}, truth, volatile)
    sub.to_csv(out / "subperiod_metrics.csv", index=False)
    by_year = yearly({OURS: ours, **baselines}, truth, volatile)
    by_year.to_csv(out / "yearly_metrics.csv", index=False)
    ci = paired_bootstrap(ours, baselines, volatile)
    ci.to_csv(out / "bootstrap_ci.csv", index=False)
    calm = ~truth["origin_date"].isin(crosscheck["origins"]).to_numpy()
    without = paired_bootstrap(ours[calm], {m: e[:, calm] for m, e in baselines.items()},
                               np.zeros(int(calm.sum()), bool))
    without = without[without["metric"].isin(["MAE_full", "MSE_full"])]
    without.to_csv(out / "bootstrap_without_vol10.csv", index=False)
    wins = seed_wins(ours, baselines, volatile)
    wins.to_csv(out / "seed_wins.csv", index=False)

    audit = fairness_audit(run_dir, result, best)
    write_json(out / "fairness_audit.json", audit)
    (out / "REPORT.md").write_text(report(result, audit, best, sub, ci, without, wins, by_year), encoding="utf-8")
    logger.info("[sealed] %s: %s", run_dir.name, result["metrics"])
    return result


# --------------------------------------------------------------------------- audit and report

def _search_summary(run_dir: Path) -> dict:
    journal = _read_json(run_dir / "logs" / "journal.json")
    nodes = [n for n in journal.get("nodes", []) if n.get("stage") != "root"]
    scored = [n for n in nodes if n.get("raw_mae") is not None]
    mode = None
    if (config := run_dir / "logs" / "config.yaml").is_file():
        mode = OmegaConf.load(config).get("llm_mode")  # the saved file has Path tags: plain YAML cannot read it
    return {"nodes": len(nodes), "scored_on_val52": len(scored), "llm_mode": mode}


def cli_isolation(run_dir: Path, llm_mode: str | None) -> dict:
    """Whether the language models of the search could read local files, from logs/cli_isolation.json (pipeline.py).
    Runs started before that file existed have none: then only a Claude-only mode, which has no tools, rules it out."""
    try:
        info = _read_json(run_dir / "logs" / "cli_isolation.json")
    except (OSError, ValueError):
        info = {}
    no_tools = llm_mode in ("claude", "duet")
    from_step = info.get("from_step", 0)
    held = bool(info.get("isolated")) and bool(info.get("agentic_shell_disabled")) and not from_step
    if held:
        status = "verified by probe" if info.get("probed") else "configured, not probed"
    elif info:
        status = f"only from step {from_step} on" if info.get("isolated") and from_step else "NOT isolated"
    else:
        status = "not recorded" + (" (Claude-only mode: no tools)" if no_tools else "")
    backends = info.get("backends") or {}
    return {"status": status, "recorded": bool(info), "could_read_local_files": not (no_tools or held),
            "agentic_shell_disabled": info.get("agentic_shell_disabled"),
            "backends": {b: {"isolated": v.get("isolated"), "flags": v.get("flags"),
                             "probe": (v.get("probe") or {}).get("result")} for b, v in backends.items()},
            "limits": [v["limit"] for v in backends.values() if v.get("limit")]}


def _other_openings(run_dir: Path) -> list[dict]:
    """Every other run whose seal was opened: each one is another look at the same evaluation period."""
    out = []
    for path in sorted(run_dir.parent.glob("*/eval/seal_lock.json")):
        if path.parents[1] != run_dir:
            lock = _read_json(path)
            out.append({"run": path.parents[1].name, "opened_at": lock.get("opened_at"),
                        "source_sha256": lock.get("source_sha256")})
    return out


def fairness_audit(run_dir: Path, result: dict, best: dict) -> dict:
    """The audit report's items A-G, each with what was verified and what stays a limit."""
    manifest = _split_manifest(run_dir)
    split_name = manifest.parent.name
    nested = split_name == "val260"
    hpo = run_dir / "hpo"
    hpo_check, split = _read_json(hpo / "check.json"), _read_json(manifest)
    champion, search = _read_json(hpo / "champion.json"), _search_summary(run_dir)
    spec = _read_json(hpo / "hpo_space.json")
    audits = {name: _read_json(hpo / f"{name}.json") for name in ("nested_transfer", "lineage_audit")
              if (hpo / f"{name}.json").is_file()}
    selection_scope = "val260 nested walk-forward" if nested else "val52 only"
    split_design = f" ({len(C.PRE2023_BLOCKS)} blocks, {len(C.NESTED_FOLDS)} nested folds)" if nested else ""
    trials = best["finished"] + best["failed"]
    probes = len(spec.get("probes", {})) + 1
    causal = result["causal_spot_check"]
    cross = result["volatile_crosscheck"]
    others = _other_openings(run_dir)
    isolation = cli_isolation(run_dir, search["llm_mode"])
    val52_runs = search["scored_on_val52"] + trials + probes
    return {
        "run": run_dir.name,
        "created_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "validation_split": split_name,
        **audits,
        "chronos": {"model": C.CHRONOS_MODEL_ID, "revision": C.CHRONOS_REVISION,
                    "release_cutoff": C.CHRONOS_RELEASE_CUTOFF},
        "sha256": {"source_solution": result["seal"]["source_sha256"],
                   "best_params": result["seal"]["best_params_sha256"],
                   "eval_data": result["seal"]["eval_data_sha256"], "submission": result["submission_sha256"],
                   "val52_df": split.get("df_sha256"),
                   "val52_fold_table": split.get("fold_val52_sha256" if nested else "fold_table_sha256"),
                   **({"val260_fold_table": split.get("fold_table_sha256")} if nested else {}),
                   "source_df": split.get("source_df_sha256")},
        "pre2023_evaluations": {"search_nodes": search["nodes"], "search_nodes_scored": search["scored_on_val52"],
                                "hpo_trials": trials, "hpo_probes": probes, "total_val52_runs": val52_runs},
        "items": {
            "A_validation_and_tuning": {
                "ok": hpo_check.get("val52_repro") is True and (
                    best["finished"] > 0 or (nested and best["trial"] == 0 and not best["tuned"])),
                "validation": f"{split_name}: {split.get('origins')} origins {split.get('first_origin')} .. "
                              f"{split.get('last_origin')}, data up to {split.get('max_dt')}{split_design}",
                "sampler": best["sampler"], "objective": best["objective"], "complete_trials": best["finished"],
                "failed_trials": best["failed"], "val52_default_mae": best["default_val_mae"],
                "val52_best_mae": best["val_mae"],
                "limit": f"The architecture search and the HPO share {split_name}, so validation scores are optimistic. The search "
                         "had more pre-2023 evaluations than the baselines' 100-trial HPO."},
            "B_evaluation": {
                "ok": result["deterministic"] and result["rows"] == C.EVAL168_ROWS,
                "origins": result["origins"], "rows": result["rows"], "two_runs_byte_identical": result["deterministic"],
                "seal_opened_at": result["seal"]["opened_at"], "other_runs_that_opened_the_seal": others,
                "limit": "Each run opens the seal once; choosing among several runs by this score would be selection on "
                         "the evaluation period."},
            "C_no_future_inputs": {
                "ok": all(hpo_check.get(k) is True for k in ("cut_eq_full", "causal_truncation"))
                and cross["identical"] and (causal is None or causal["ok"]),
                "val_cut_equals_full": hpo_check.get("cut_eq_full"),
                "val_origin_truncation": hpo_check.get("causal_truncation"),
                "eval_origin_truncation": causal["origins"] if causal else "not run",
                "volatile_pairs_official_equal_strict": cross["identical"], "volatile_pairs": cross["pairs"],
                "limit": "Publication dates and later revisions of the raw data cannot be verified from the local "
                         "CSV. The HPO pre-check tests whether later rows change the default's predictions at two "
                         "validation origins."},
            "D_information_set": {
                "ok": True, "variables": len(C.ALLOWED_VARIABLES), "chronos_revision": C.CHRONOS_REVISION,
                "after_release_metrics": "subperiod_metrics.csv",
                "limit": "Chronos-2 is a pretrained foundation model, the deep-learning baselines train on this data "
                         "alone; its pretraining data may overlap the origins before its release."},
            "E_search_space": {
                "ok": not best["boundary_hits"], "tuned": best["tuned"], "dropped_unused": best["dropped_unused"],
                "boundary_hits": best["boundary_hits"],
                "limit": f"Parameters that change no {split_name} prediction keep their default. "
                         "A boundary hit is reported when a selected value is near the limit of its search range."},
            "F_selection_history": {
                "ok": True, "seed": "HARF fair baseline in PARAMS/HPO_SPACE form", "champion_node": champion.get("node_id"),
                "champion_step": champion.get("step"), "selected_on": selection_scope, "llm_mode": search["llm_mode"],
                "llm_could_read_local_files": isolation["could_read_local_files"], "cli_isolation": isolation,
                "limit": "The baseline was developed by the paper's authors with their own history. The "
                         "language models that wrote the code have general knowledge of the evaluation period from "
                         "their training"
                         + ("; in this LLM mode some of them could also read local files, including the sealed data."
                            if isolation["could_read_local_files"] else ".")
                         + "".join(f" Note: {x}." for x in isolation["limits"])},
            "G_uncertainty": {
                "ok": bool(result["baselines"]), "bootstrap": "bootstrap_ci.csv", "seed_wins": "seed_wins.csv",
                "without_volatile_origins": "bootstrap_without_vol10.csv",
                "method": f"paired circular moving-block bootstrap over origins, blocks {list(BLOCKS)} weeks, "
                          f"{DRAWS} draws, seed {BOOT_SEED}",
                "baseline_warnings": result["baseline_warnings"],
                "limit": "The volatile subset has 10 origins, so its intervals are wide."},
        },
    }


def _table(frame: pd.DataFrame, digits: int = 3) -> str:
    """A GitHub-markdown table."""
    def cell(v) -> str:
        if isinstance(v, (float, np.floating)):
            return "" if math.isnan(v) else f"{v:.{digits}f}"
        return str(v)
    head = [str(c) for c in frame.columns]
    rows = [[cell(v) for v in row] for row in frame.itertuples(index=False)]
    return "\n".join("| " + " | ".join(r) + " |" for r in [head, ["---"] * len(head), *rows])


def report(result: dict, audit: dict, best: dict, sub: pd.DataFrame, ci: pd.DataFrame, without: pd.DataFrame,
           wins: pd.DataFrame, by_year: pd.DataFrame | None = None) -> str:
    board = pd.DataFrame([{"model": OURS, "seeds": 1, **result["metrics"]},
                          *({"model": m, "seeds": r["seeds"], **{k: r[k] for k in MEASURES}}
                            for m, r in result["baselines"].items())])
    items = pd.DataFrame([{"item": k, "check": "PASS" if v["ok"] else "ATTENTION", "limit": v["limit"]}
                          for k, v in audit["items"].items()])
    params = pd.DataFrame([{"parameter": k, "default": best["default_params"][k], "tuned": v,
                            "searched": "yes" if k in best["tuned"] else "no"} for k, v in best["params"].items()])
    evals = audit["pre2023_evaluations"]
    win_table = wins.pivot(index="model", columns="metric", values="ours_wins")[list(MEASURES)].reset_index() \
        if len(wins) else wins
    if len(wins):
        win_table.insert(1, "seeds", win_table["model"].map(wins.groupby("model")["seeds"].first()))
    guard = "; ".join(result["guardrail_messages"]) or "none"
    cross = result["volatile_crosscheck"]
    causal = result["causal_spot_check"]
    isolation = audit["items"]["F_selection_history"].get("cli_isolation") or {}
    probes = ", ".join(f"{b}: {v['probe'] or 'not probed'}" for b, v in (isolation.get("backends") or {}).items())
    val52 = best.get("val52_metrics") or {"MAE_full": best["val_mae"]}
    comparison = pd.DataFrame([{"metric": key, "val52": val52.get(key, np.nan), "eval168": result["metrics"][key]}
                               for key in MEASURES])
    transfer = ""
    if nested := audit.get("nested_transfer"):
        def fold_table(summary):
            return _table(pd.DataFrame([
                {"fold": fold, "chosen_trial": stats["chosen_trial"],
                 "IS → OOS L6": f"{stats['is_l6']:.4f} → {stats['oos_l6']:.4f}",
                 "IS → OOS mean rank": f"{stats['is_mean_rank']:.3f} → {stats['oos_mean_rank']:.3f}",
                 "rank_degradation": stats["rank_degradation"], "oos_gain_vs_default": stats["oos_gain_vs_default"]}
                for fold, stats in summary["folds"].items()
            ]), digits=4)

        startup_blind = nested.get("pool") == "prespecified_oos_blind_startup"
        pool_description = (
            "The primary audit uses the fixed default and the prespecified startup trials sampled without OOS scores."
            if startup_blind else "This earlier audit uses the full trial pool and is retrospective."
        )
        transfer = f"""
## Pre-2023 Nested Walk-Forward Transfer Audit

{pool_description}
Each fold selects a trial using labels mature at its first held-out origin and measures transfer on the next block.

{fold_table(nested)}
"""
        if retrospective := nested.get("retrospective_all_trials"):
            transfer += f"""
### Retrospective Full-Pool Audit

The full pool includes adaptive trials proposed using scores from all validation blocks.

{fold_table(retrospective)}
"""
        if "retrospective_window_bootstrap" in best or "selection_bootstrap" in best:
            transfer += "\nThe deployment bootstrap reuses the windows that selected the top trial and is retrospective.\n"
    lineage_note = ""
    if lineage := audit.get("lineage_audit"):
        lineage_note = f"""
## Lineage Arm Audit

Status: {lineage['status']}. Original champion `{lineage['original_node_id']}`, selected `{lineage['selected_node_id']}`.
"""
    year_table = "" if by_year is None or by_year.empty else f"""
## Year by year

Calendar year of the origin. MAE_gain = the baseline's Full MAE - ours (positive: ours is better); gain_part = how
much of our Full MAE gain over all years comes from that year (a baseline's parts add up to the gain), so one large part
means the advantage is concentrated there. Volatile and stable columns are in yearly_metrics.csv.

{_table(by_year[['year', 'origins', 'volatile_rows', 'model', 'MAE_full', 'MSE_full', 'MAE_gain', 'gain_part']])}
"""
    return f"""# Sealed evaluation: {result['run']}

168 origins (2023-01-02 .. 2026-03-16), {result['rows']:,} predictions, opened once on {result['seal']['opened_at']}.

## Result

{_table(board)}

Deep-learning rows are means over their seeds. Detail of ours: {", ".join(f"{k} {v:.3f}" for k, v in result['detail'].items())}.

Guardrails vs the original paper baseline: {"met" if result['feasible'] else "NOT met"} (violations: {guard}).

## Difference to each baseline, 95% CI

delta = baseline loss - our loss, so a positive interval means ours is better. Paired moving-block bootstrap over
origins, 4-week blocks (8 and 12 in bootstrap_ci.csv).

{_table(ci[ci['block_weeks'] == 4].drop(columns=['block_weeks', 'valid_draws']))}

Without the {len(cross['origins'])} volatile origins ({", ".join(cross['origins'])}):

{_table(without[without['block_weeks'] == 4].drop(columns=['block_weeks', 'valid_draws']))}

Number of baseline seeds ours beats:

{_table(win_table)}

## Before and after the Chronos-2 release ({C.CHRONOS_RELEASE_CUTOFF})

{_table(sub)}
{year_table}
## How it was chosen

- Champion node `{audit['items']['F_selection_history']['champion_node']}`, selected on {audit['items']['F_selection_history']['selected_on']}.
- Runs on {audit.get('validation_split', 'val52')} before the seal was opened: {evals['total_val52_runs']} ({evals['search_nodes_scored']} search nodes, {evals['hpo_trials']} HPO trials, {evals['hpo_probes']} probes).
- val52 MAE: {best['default_val_mae']} with the solution's own parameters, {best['val_mae']} tuned.

{_table(params)}
{transfer}{lineage_note}
## Pre-2023 val52 vs Sealed eval168 Comparison

{_table(comparison)}

## Fairness audit

{_table(items)}

- Two sealed runs byte-identical: yes. Submission SHA-256 `{result['submission_sha256']}`.
- Volatile pairs, official vs strictly causal thresholds: {"identical" if cross['identical'] else "DIFFERENT"} ({cross['pairs']} pairs, {cross['rows']} rows).
- Re-run on data cut at the origin: {"same predictions at " + ", ".join(causal['origins']) if causal else "not run"}.
- Parameters at a bound of their range: {", ".join(f"{h['param']}={h['value']} ({h['bound']})" for h in best['boundary_hits']) or "none"}.
- Chronos-2 `{C.CHRONOS_MODEL_ID}` revision `{C.CHRONOS_REVISION}`.
- CLI isolation during the search: {isolation.get('status', 'not recorded')}{f" ({probes})" if probes else ""}.
- Other runs that opened the seal: {len(audit['items']['B_evaluation']['other_runs_that_opened_the_seal'])}.
"""


# --------------------------------------------------------------------------- Stage 4

def leaderboard_label(run_dir: Path) -> str:
    run_dir = Path(run_dir).resolve()
    scope = "nested-pre2023" if (run_dir / "splits" / "val260").is_dir() else "val52-evolved"
    return f"HARF evolve {run_dir.name} ({scope} + HPO, sealed eval)"


def update_leaderboard(path: Path, label: str, metrics: dict[str, float], feasible: bool | None,
                       snapshot: Path | None = None) -> pd.DataFrame:
    """Add `label` (or replace its row), recompute the ranks and swap the new file in (no backup copy)."""
    path = Path(path)
    board = pd.read_csv(path, float_precision="round_trip", dtype={"feasible": object})
    ranks = [f"rank_{m}" for m in MEASURES]
    expected = ["model", "tuned_pre2023_val", "n", *MEASURES, "feasible", *ranks, "mean_rank"]
    if list(board.columns) != expected:
        raise ValueError(f"{path}: unexpected columns {list(board.columns)}")
    row = {"model": label, "tuned_pre2023_val": "o", "n": 1,  # evolved and tuned on val52 (pre-2023)
           **{m: float(metrics[m]) for m in MEASURES},
           "feasible": None if feasible is None else str(bool(feasible))}
    board = board[board["model"] != label]
    board = pd.concat([board, pd.DataFrame([row]).reindex(columns=expected).astype({"feasible": object})],
                      ignore_index=True)
    if board[list(MEASURES)].isna().any().any():
        raise ValueError(f"{path}: a row has no score")
    for m, r in zip(MEASURES, ranks):
        board[r] = board[m].rank(method="min").astype(int)
    board["mean_rank"] = board[ranks].mean(axis=1)
    board["n"] = board["n"].astype(int)
    board = board.sort_values("mean_rank", kind="stable").reset_index(drop=True)

    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    board.to_csv(tmp, index=False)
    if tmp.read_bytes() == path.read_bytes():
        tmp.unlink()  # already there
    else:
        shutil.copymode(path, tmp)
        os.replace(tmp, path)
    if snapshot is not None:
        snapshot.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, snapshot)
    return board


def publish_to(run_dir: Path, leaderboard: Path) -> pd.DataFrame:
    run_dir, leaderboard = Path(run_dir).resolve(), Path(leaderboard)
    if (run_dir / SMOKE_MARKER).is_file() and leaderboard.resolve() == REAL_LEADERBOARD.resolve():
        raise RuntimeError(f"{run_dir} is a smoke run: it must not enter {REAL_LEADERBOARD}")
    result = _read_json(run_dir / "eval" / "metrics.json")
    if not result:
        raise RuntimeError(f"{run_dir}: no sealed evaluation to publish")
    board = update_leaderboard(leaderboard, leaderboard_label(run_dir), result["metrics"], result["feasible"],
                               run_dir / "eval" / "leaderboard_snapshot.csv")
    logger.info("[leaderboard] %s updated:\n%s", leaderboard, board[["model", *MEASURES, "mean_rank"]].to_string())
    return board


def run_all(run_root: Path | str, cfg) -> dict:
    """The pipeline's Stage 3, with the pipeline's configuration."""
    p = cfg.pipeline
    return evaluate(Path(run_root), Path(cfg.source_data_dir), Path(p.myoil_out_dir),
                    spot_check=bool(p.eval_causal_spot_check), timeout=float(cfg.exec.timeout), slots=int(p.hpo_slots))


def publish(run_root: Path | str, cfg) -> pd.DataFrame:
    """The pipeline's Stage 4."""
    return publish_to(Path(run_root), Path(cfg.pipeline.leaderboard_path))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--source-data-dir", type=Path, default=ML / "harf_task" / "data14")
    ap.add_argument("--myoil-out", type=Path, default=MYOIL_OUT)
    ap.add_argument("--leaderboard-path", type=Path, help="leaderboard to update (default: none)")
    ap.add_argument("--full-causal-audit", action="store_true", help="re-run all 168 origins on cut data")
    ap.add_argument("--no-spot-check", action="store_true")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)s: %(message)s")
    result = evaluate(args.run_dir, args.source_data_dir, args.myoil_out, spot_check=not args.no_spot_check,
                      full_causal_audit=args.full_causal_audit)
    print(json.dumps({"metrics": result["metrics"], "feasible": result["feasible"]}, indent=1))
    if args.leaderboard_path:
        publish_to(args.run_dir, args.leaderboard_path)


if __name__ == "__main__":
    main()
