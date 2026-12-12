"""Build and verify physically cut data bundles for the fair search and HPO."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd

from harf_runtime import START_DATE
from harf_runtime import constants as C

H = C.HORIZON
INPUT_FILES = ("df.csv", "fold_table.csv")  # what a run's ./input holds
MANIFEST = "manifest.json"


def sha256(path: Path | str) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _validation_folds(df: pd.DataFrame, origins: int, expected_span: tuple[str, str]) -> pd.DataFrame:
    dates = pd.to_datetime(df["dt"]).sort_values()
    dates = dates[dates >= pd.Timestamp(START_DATE)].reset_index(drop=True)
    first_eval = dates[dates == pd.Timestamp(C.VAL_FIRST_EVAL)]
    if len(first_eval) != 1:
        raise RuntimeError(f"df.csv has no row for {C.VAL_FIRST_EVAL}")
    last = int(first_eval.index[0]) - H
    rows = []
    for fold, o in enumerate(range(last - origins + 1, last + 1), 1):
        row = dict(fold=fold, origin_idx=o, origin_dt=dates[o].date(), history_start_idx=o - 15,
                   history_start_dt=dates[o - 15].date(), train_end_idx_for_mi=o - H,
                   train_end_dt_for_mi=dates[o - H].date())
        for h in range(1, H + 1):
            row[f"future_{h}_idx"], row[f"future_{h}_dt"] = o + h, dates[o + h].date()
        rows.append(row)
    out = pd.DataFrame(rows)
    span = (str(out["origin_dt"].iloc[0]), str(out["origin_dt"].iloc[-1]))
    if span != expected_span:
        raise RuntimeError(f"validation origins {span}, expected {expected_span}")
    return out


def val_folds(df: pd.DataFrame, n: int | None = None) -> pd.DataFrame:
    """Fold table for val52, optionally limited to the first n origins."""
    out = _validation_folds(df, C.VAL52_ORIGINS, (C.VAL52_START, C.VAL52_END))
    return out if n is None else out.iloc[:n]


def val260_folds(df: pd.DataFrame, n: int | None = None) -> pd.DataFrame:
    """Fold table for the five nested validation blocks, optionally limited to the first n origins."""
    out = _validation_folds(df, C.VAL260_ORIGINS, (C.VAL260_START, C.VAL260_END))
    val52_dates = out["origin_dt"].iloc[C.PRE208_ORIGINS:]
    span = (str(val52_dates.iloc[0]), str(val52_dates.iloc[-1]))
    if span != (C.VAL52_START, C.VAL52_END):
        raise RuntimeError(f"last validation block spans {span}, expected {(C.VAL52_START, C.VAL52_END)}")
    return out if n is None else out.iloc[:n]


def _write_cut_df(source: Path, out: Path) -> pd.DataFrame:
    out.mkdir(parents=True, exist_ok=True)
    lines = (source / "df.csv").read_text(encoding="utf-8").splitlines(keepends=True)
    dates = pd.to_datetime(pd.read_csv(source / "df.csv", usecols=["dt"])["dt"])
    cutoff = pd.Timestamp(C.VAL_FIRST_EVAL)
    kept = [line for line, dt in zip(lines[1:], dates, strict=True) if dt <= cutoff]  # the rows keep their bytes
    (out / "df.csv").write_text("".join([lines[0], *kept]), encoding="utf-8")

    cut = pd.read_csv(out / "df.csv", parse_dates=["dt"])
    if set(cut.columns) != {"dt", *C.ALLOWED_VARIABLES}:
        raise RuntimeError(f"{source}/df.csv must hold dt + the {len(C.ALLOWED_VARIABLES)} allowed variables, "
                           f"got {list(cut.columns)}")
    if cut["dt"].max() != cutoff:
        raise RuntimeError(f"cut df.csv ends at {cut['dt'].max()}, expected {cutoff}")
    return cut


def _write_fold_table(source: Path, out: Path, folds: pd.DataFrame) -> None:
    columns = list(pd.read_csv(source / "fold_table.csv", nrows=0).columns)
    if list(folds.columns) != columns:
        raise RuntimeError(f"fold table columns {list(folds.columns)} differ from the source's {columns}")
    folds.to_csv(out / "fold_table.csv", index=False)


def build_val52_bundle(source_data_dir: Path | str, out_dir: Path | str) -> dict:
    """Write the cut data, val52 folds, a two-origin smoke split and their manifest."""
    source, out = Path(source_data_dir), Path(out_dir)
    cut = _write_cut_df(source, out)
    folds = val_folds(cut)
    _write_fold_table(source, out, folds)
    val_folds(cut, 2).to_csv(out / "fold_val2.csv", index=False)

    manifest = {
        "max_dt": str(cut["dt"].max().date()),
        "rows": int(len(cut)),
        "origins": int(len(folds)),
        "first_origin": C.VAL52_START,
        "last_origin": C.VAL52_END,
        "df_sha256": sha256(out / "df.csv"),
        "fold_table_sha256": sha256(out / "fold_table.csv"),
        "source_df_sha256": sha256(source / "df.csv"),
        "source_fold_table_sha256": sha256(source / "fold_table.csv"),
    }
    (out / MANIFEST).write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
    return manifest


def build_val260_bundle(source_data_dir: Path | str, out_dir: Path | str) -> dict:
    """Write the cut data, nested folds, val52 and val2 subsets, and their manifest."""
    source, out = Path(source_data_dir), Path(out_dir)
    cut = _write_cut_df(source, out)
    folds = val260_folds(cut)
    _write_fold_table(source, out, folds)
    val52 = folds.iloc[C.PRE208_ORIGINS:].assign(fold=range(1, C.VAL52_ORIGINS + 1))
    val52.to_csv(out / "fold_val52.csv", index=False)
    val52.iloc[:2].to_csv(out / "fold_val2.csv", index=False)

    manifest = {
        "mode": "val260_nested",
        "max_dt": str(cut["dt"].max().date()),
        "rows": int(len(cut)),
        "origins": int(len(folds)),
        "first_origin": C.VAL260_START,
        "last_origin": C.VAL260_END,
        "val52_first_origin": C.VAL52_START,
        "val52_last_origin": C.VAL52_END,
        "df_sha256": sha256(out / "df.csv"),
        "fold_table_sha256": sha256(out / "fold_table.csv"),
        "fold_val52_sha256": sha256(out / "fold_val52.csv"),
        "source_df_sha256": sha256(source / "df.csv"),
        "source_fold_table_sha256": sha256(source / "fold_table.csv"),
    }
    (out / MANIFEST).write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
    return manifest


def verify_sealed_workspace(workspace_input_dir: Path | str) -> dict:
    """Raise RuntimeError unless the folder holds cut data and a supported validation table."""
    folder = Path(workspace_input_dir)
    missing = [name for name in INPUT_FILES if not (folder / name).is_file()]
    if missing:
        raise RuntimeError(f"SEAL CHECK: {folder} has no {', '.join(missing)}")
    allowed = {*INPUT_FILES, "fold_val2.csv", "fold_val52.csv", MANIFEST}
    extra = sorted(p.name for p in folder.iterdir() if p.name not in allowed)
    if extra:
        raise RuntimeError(f"SEAL CHECK: unexpected files in {folder}: {extra}")
    dates = pd.to_datetime(pd.read_csv(folder / "df.csv", usecols=["dt"])["dt"], errors="coerce")
    if dates.empty or dates.isna().any():
        raise RuntimeError(f"SEAL BROKEN: {folder}/df.csv has missing dates")
    if dates.max() > pd.Timestamp(C.VAL_FIRST_EVAL):
        raise RuntimeError(f"SEAL BROKEN: {folder}/df.csv reaches {dates.max().date()}, past {C.VAL_FIRST_EVAL}: "
                           "evaluation data must never be mounted during evolution or HPO")
    folds = pd.read_csv(folder / "fold_table.csv")
    span = None
    if len(folds) and "origin_dt" in folds:
        span = (str(folds["origin_dt"].iloc[0])[:10], str(folds["origin_dt"].iloc[-1])[:10])
    expected = {
        C.VAL52_ORIGINS: (C.VAL52_START, C.VAL52_END),
        C.VAL260_ORIGINS: (C.VAL260_START, C.VAL260_END),
    }
    if len(folds) not in expected or span != expected[len(folds)]:
        raise RuntimeError(f"SEAL BROKEN: {folder}/fold_table.csv lists {len(folds)} origins {span}, "
                           f"expected one of {expected}")
    df_sha, fold_sha = sha256(folder / "df.csv"), sha256(folder / "fold_table.csv")
    manifest_path = folder / MANIFEST
    if manifest_path.is_file():
        saved = json.loads(manifest_path.read_text(encoding="utf-8"))
        checks = [("df.csv", "df_sha256", df_sha), ("fold_table.csv", "fold_table_sha256", fold_sha)]
        if (folder / "fold_val52.csv").is_file() and "fold_val52_sha256" in saved:
            checks.append(("fold_val52.csv", "fold_val52_sha256", sha256(folder / "fold_val52.csv")))
        for fname, key, actual in checks:
            if saved.get(key) and saved[key] != actual:
                raise RuntimeError(f"SEAL BROKEN: {folder}/{fname} hash differs from {MANIFEST}")
    return {"max_dt": str(dates.max().date()), "rows": int(len(dates)), "origins": int(len(folds)),
            "df_sha256": df_sha, "fold_table_sha256": fold_sha}
