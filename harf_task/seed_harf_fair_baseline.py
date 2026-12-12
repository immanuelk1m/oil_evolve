#!/usr/bin/env python3
"""HARF fair baseline seed: pure zero-shot Chronos-2 + causal joint retrieval.

Clean, modular single-pipeline distillation of the HARF baseline, in the PARAMS + HPO_SPACE form:
- Model: amazon/chronos-2 (zero-shot, 0.5 quantile, multivariate group, cross-learning)
- Retrieval: joint over the four targets, shape-sorted top-K analog windows
- Features: the 14 base variables + spread, relative-return and reversal features
- Covariates: top causal (expanding) mutual information + future step / terminal step indicators
- PARAMS holds every tunable constant and HPO_SPACE its search range; the automated HPO that follows the
  architecture search rewrites only PARAMS
- Infrastructure (data loading, per-origin parallelism, Chronos-2 on all GPUs, submission) is harf_runtime
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from harf_runtime import (
    EPS,
    HORIZON,
    OIL_TARGETS,
    causal_fill_numeric,
    discrete_mi,
    finish,
    load_data,
    rolling_drawdown,
    rolling_robust_z,
    run_origins,
    safe_log_return,
)

# ---------------------------------------------------------------------------
# Tunable parameters (defaults + search space of the automated HPO)
# ---------------------------------------------------------------------------
PARAMS = {
    "HISTORY_LENGTH": 16,
    "FIXED_K": 3,
    "CANDIDATE_POOL_SIZE": 24,
    "MAX_CHRONOS_COVARIATES": 24,
    "POINT_DECAY": 0.96,
    "ROLLING_Z_WINDOW": 26,
    "SLOPE_WINDOW": 4,
    "VOL_WINDOW": 8,
}

HPO_SPACE = {
    "HISTORY_LENGTH": {"kind": "cat", "choices": [8, 12, 16, 24, 32, 48, 64, 96]},
    "FIXED_K": {"kind": "int", "low": 1, "high": 10},
    "CANDIDATE_POOL_SIZE": {"kind": "cat", "choices": [12, 16, 24, 32, 48]},
    "MAX_CHRONOS_COVARIATES": {"kind": "cat", "choices": [8, 12, 16, 24, 32]},
    "POINT_DECAY": {"kind": "float", "low": 0.80, "high": 1.00},
    "ROLLING_Z_WINDOW": {"kind": "cat", "choices": [13, 26, 39, 52]},
    "SLOPE_WINDOW": {"kind": "cat", "choices": [2, 4, 6, 8]},
    "VOL_WINDOW": {"kind": "cat", "choices": [4, 8, 12, 16]},
}

HISTORY_LENGTH = PARAMS["HISTORY_LENGTH"]
FIXED_K = PARAMS["FIXED_K"]
CANDIDATE_POOL_SIZE = PARAMS["CANDIDATE_POOL_SIZE"]
MAX_CHRONOS_COVARIATES = PARAMS["MAX_CHRONOS_COVARIATES"]
POINT_DECAY = PARAMS["POINT_DECAY"]
ROLLING_Z_WINDOW = PARAMS["ROLLING_Z_WINDOW"]
SLOPE_WINDOW = PARAMS["SLOPE_WINDOW"]
VOL_WINDOW = PARAMS["VOL_WINDOW"]

# Fixed by the architecture
N_MI_BINS = 8
CHRONOS_QUANTILE = 0.5

BASE_VARIABLES = [
    "USEPUINDXD",
    "Idx_SnPVIX",
    "Com_DubaiOil",
    "Com_OmanOil",
    "Com_BrentCrudeOil",
    "Com_CrudeOil",
    "Com_Petronet_Kerosene",
    "Com_Petronet_HSFO_180cst_3_5pct",
    "Com_Petronet_Naphtha",
    "Com_Petronet_Gasoline_92RON",
    "GPRD_THREAT",
    "GPRD",
    "GPRD_ACT",
    "N10D",
]


@dataclass
class KBWindow:
    start_idx: int
    origin_idx: int
    end_idx: int
    mp_distance: float = float("inf")
    shape_score: float = float("-inf")
    final_rank: int = 0


# ---------------------------------------------------------------------------
# 1. Causal Data Loading & Feature Engineering
# ---------------------------------------------------------------------------
def build_features(df: pd.DataFrame, variables: list[str]) -> tuple[pd.DataFrame, list[str]]:
    feature_data: dict[str, pd.Series] = {"dt": df["dt"]}

    def add_block(v: str, x: pd.Series, log_return: bool = True) -> None:
        ret = safe_log_return(x) if log_return else pd.to_numeric(x, errors="coerce").astype(float).diff()
        feature_data[f"ret__{v}"] = ret
        feature_data[f"z__{v}"] = rolling_robust_z(x, ROLLING_Z_WINDOW)
        feature_data[f"slope__{v}"] = (x - x.shift(SLOPE_WINDOW)) / float(SLOPE_WINDOW)
        feature_data[f"vol__{v}"] = ret.rolling(VOL_WINDOW, min_periods=max(3, VOL_WINDOW // 2)).std()

    for v in variables:
        add_block(v, pd.to_numeric(df[v], errors="coerce").astype(float), log_return=True)

    # Cross-target coherence, spreads, reversal & Dubai/Oman surge reversal features (strictly causal)
    oil_logs = pd.DataFrame({
        t: np.log(pd.to_numeric(df[t], errors="coerce").astype(float).clip(lower=EPS))
        for t in OIL_TARGETS
    })
    complex_log = oil_logs.mean(axis=1)
    complex_ret = complex_log.diff().fillna(0.0)
    add_block("OilComplex_LogMean", np.exp(complex_log), log_return=True)
    add_block("OilComplex_ReturnLevel", complex_ret, log_return=False)

    for t in OIL_TARGETS:
        add_block(f"OilRelLog__{t}", oil_logs[t] - complex_log, log_return=False)
        add_block(f"OilRelRet__{t}", oil_logs[t].diff().fillna(0.0) - complex_ret, log_return=False)

    for i, left in enumerate(OIL_TARGETS):
        for right in OIL_TARGETS[i + 1 :]:
            add_block(f"OilSpreadLog__{left}__{right}", oil_logs[left] - oil_logs[right], log_return=False)

    reversal_sources = {**{t: oil_logs[t] for t in OIL_TARGETS}, "OilComplex": complex_log}
    for name, lp in reversal_sources.items():
        r4 = lp - lp.shift(4)
        r8 = lp - lp.shift(8)
        feature_data[f"ret4__Reversal__{name}"] = r4
        feature_data[f"ret8__Reversal__{name}"] = r8
        feature_data[f"accel4_8__Reversal__{name}"] = r4 - r8
        feature_data[f"drawdown8__Reversal__{name}"] = rolling_drawdown(lp, 8)
        feature_data[f"drawdown16__Reversal__{name}"] = rolling_drawdown(lp, 16)

    ref_logs = {
        "Brent": oil_logs["Com_BrentCrudeOil"],
        "Crude": oil_logs["Com_CrudeOil"],
        "OilComplex": complex_log,
    }
    for t in ("Com_DubaiOil", "Com_OmanOil"):
        for ref_name, ref_log in ref_logs.items():
            rel = oil_logs[t] - ref_log
            rr4 = rel - rel.shift(4)
            rr8 = rel - rel.shift(8)
            feature_data[f"relret4__DubaiOmanSurge__{t}__{ref_name}"] = rr4
            feature_data[f"relret8__DubaiOmanSurge__{t}__{ref_name}"] = rr8
            feature_data[f"relaccel4_8__DubaiOmanSurge__{t}__{ref_name}"] = rr4 - rr8
            feature_data[f"reldrawdown8__DubaiOmanSurge__{t}__{ref_name}"] = rolling_drawdown(rel, 8)
            feature_data[f"reldrawdown16__DubaiOmanSurge__{t}__{ref_name}"] = rolling_drawdown(rel, 16)

    feat = pd.DataFrame(feature_data)
    feature_cols = [c for c in feat.columns if c != "dt"]
    feat[feature_cols] = feat[feature_cols].replace([np.inf, -np.inf], np.nan).ffill().fillna(0.0).astype(float)
    return feat, feature_cols


def var_from_feature(col: str) -> str:
    return col.split("__", 1)[1] if "__" in col else col


def is_target_feature(col: str, target: str) -> bool:
    return var_from_feature(col) == target


def allowed_future_feature(col: str) -> bool:
    return var_from_feature(col) not in OIL_TARGETS


# ---------------------------------------------------------------------------
# 2. Causal MI Weighting, Scaling & Joint Four-Target Shape Retrieval
# ---------------------------------------------------------------------------
def compute_mi_weights(
    df: pd.DataFrame,
    feat_vals: np.ndarray,
    feature_cols: list[str],
    target: str,
    origin_idx: int,
) -> dict[str, float]:
    max_i = origin_idx - HORIZON
    if max_i <= 30:
        return {c: 1.0 if is_target_feature(c, target) else 0.1 for c in feature_cols}

    prices = df[target].to_numpy(dtype=float)
    y = np.log(np.clip(prices[HORIZON : max_i + HORIZON + 1], EPS, None) / np.clip(prices[: max_i + 1], EPS, None))
    weights: dict[str, float] = {}
    for j, c in enumerate(feature_cols):
        if is_target_feature(c, target):
            weights[c] = 1.0
        else:
            weights[c] = discrete_mi(feat_vals[: max_i + 1, j], y, N_MI_BINS)

    max_score = max((v for c, v in weights.items() if not is_target_feature(c, target)), default=0.0)
    for c in feature_cols:
        if not is_target_feature(c, target):
            weights[c] = 0.1 if max_score <= EPS else float(weights[c] / (max_score + EPS))
    return weights


def make_causal_scaler(feat_vals: np.ndarray, origin_idx: int) -> tuple[np.ndarray, np.ndarray]:
    hist = feat_vals[: origin_idx + 1]
    med = np.nanmedian(hist, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    q75 = np.nanpercentile(hist, 75, axis=0)
    q25 = np.nanpercentile(hist, 25, axis=0)
    iqr = q75 - q25
    std = np.nanstd(hist, axis=0, ddof=1)
    scale = np.where((np.isfinite(iqr)) & (iqr > 0.0), iqr, np.where((np.isfinite(std)) & (std > 0.0), std, 1.0))
    return med, scale


def make_point_weights(feature_cols: list[str]) -> np.ndarray:
    total_len = HISTORY_LENGTH + HORIZON
    w = np.zeros((total_len, len(feature_cols)), dtype=float)
    for t in range(HISTORY_LENGTH):
        w[t, :] = POINT_DECAY ** (HISTORY_LENGTH - 1 - t)
    allowed_mask = np.array([1.0 if allowed_future_feature(c) else 0.0 for c in feature_cols], dtype=float)
    w[HISTORY_LENGTH:, :] = allowed_mask[None, :]
    return w


def retrieve_joint_contexts(
    df: pd.DataFrame,
    feat_vals: np.ndarray,
    feature_cols: list[str],
    point_w: np.ndarray,
    origin_idx: int,
) -> tuple[list[KBWindow], dict[str, dict[str, float]], np.ndarray, np.ndarray]:
    med, scale = make_causal_scaler(feat_vals, origin_idx)
    scaled_all = (feat_vals[: origin_idx + 1] - med[None, :]) / (scale[None, :] + EPS)

    # Build per-target unified weights and query matrices
    allowed_mask = np.array([allowed_future_feature(c) for c in feature_cols], dtype=bool)
    hist_start = origin_idx - HISTORY_LENGTH + 1
    q_base = np.zeros((HISTORY_LENGTH + HORIZON, len(feature_cols)), dtype=float)
    q_base[:HISTORY_LENGTH, :] = scaled_all[hist_start : origin_idx + 1]
    q_base[HISTORY_LENGTH:, allowed_mask] = scaled_all[origin_idx, allowed_mask]

    mi_by_target: dict[str, dict[str, float]] = {}
    sqrt_w_list: list[np.ndarray] = []
    q_weighted_list: list[np.ndarray] = []
    q_norms: list[float] = []

    for target in OIL_TARGETS:
        mi_w = compute_mi_weights(df, feat_vals, feature_cols, target, origin_idx)
        mi_by_target[target] = mi_w
        vec_w = np.array([mi_w[c] for c in feature_cols], dtype=float)
        unified_w = np.maximum(point_w * vec_w[None, :], 0.0)
        sw = np.sqrt(unified_w)
        qw = (q_base * sw).ravel()
        sqrt_w_list.append(sw)
        q_weighted_list.append(qw)
        q_norms.append(float(np.linalg.norm(qw)))

    # Strictly causal non-overlapping candidate windows: o + H < origin_idx - L + 1
    min_cand = HISTORY_LENGTH - 1
    max_cand = hist_start - HORIZON - 1
    if max_cand < min_cand:
        raise RuntimeError(f"No causal KB windows for origin_idx={origin_idx}")

    cand_origins = list(range(min_cand, max_cand + 1))

    # Vectorized candidate tensor: (M, L+H, F)
    cand_tensor = np.stack(
        [scaled_all[oi - HISTORY_LENGTH + 1 : oi + HORIZON + 1] for oi in cand_origins],
        axis=0,
    )
    m = len(cand_origins)
    mean_dist = np.zeros(m, dtype=float)
    mean_shape = np.zeros(m, dtype=float)

    for sw, qw, qn in zip(sqrt_w_list, q_weighted_list, q_norms):
        cw = (cand_tensor * sw[None, :, :]).reshape(m, -1)
        diff = cw - qw[None, :]
        dists = np.sqrt(np.sum(diff * diff, axis=1) + EPS)
        c_norms = np.linalg.norm(cw, axis=1)
        sims = (cw @ qw) / (qn * c_norms + EPS)
        mean_dist += dists
        mean_shape += sims

    mean_dist /= len(OIL_TARGETS)
    mean_shape /= len(OIL_TARGETS)

    order = np.argsort(-mean_shape, kind="mergesort")[:CANDIDATE_POOL_SIZE]
    ranked: list[KBWindow] = []
    for rank, idx in enumerate(order, start=1):
        oi = cand_origins[int(idx)]
        ranked.append(
            KBWindow(
                start_idx=oi - HISTORY_LENGTH + 1,
                origin_idx=oi,
                end_idx=oi + HORIZON,
                mp_distance=float(mean_dist[idx]),
                shape_score=float(mean_shape[idx]),
                final_rank=rank,
            )
        )
    return ranked[:FIXED_K], mi_by_target, med, scale


# ---------------------------------------------------------------------------
# 3. Chronos-2 Zero-Shot Multivariate Group Inference
# ---------------------------------------------------------------------------
def choose_group_covariates(
    feature_cols: list[str],
    mi_by_target: dict[str, dict[str, float]],
) -> list[str]:
    covs = [c for c in feature_cols if allowed_future_feature(c)]
    group_mi = {
        c: float(np.mean([mi_by_target[t].get(c, 0.0) for t in OIL_TARGETS]))
        for c in covs
    }
    return sorted(covs, key=lambda c: group_mi[c], reverse=True)[:MAX_CHRONOS_COVARIATES]


def step_signal_values(h: int) -> dict[str, float]:
    return {
        "future_step_frac": float(h) / float(HORIZON),
        "terminal_step": 1.0 if int(h) == HORIZON else 0.0,
    }


def make_chronos_frames(
    df: pd.DataFrame,
    feat_vals: np.ndarray,
    col_to_idx: dict[str, int],
    origin_idx: int,
    selected_contexts: list[KBWindow],
    cov_cols: list[str],
    med: np.ndarray,
    scale: np.ndarray,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    cov_idxs = [col_to_idx[c] for c in cov_cols]
    med_c = med[cov_idxs]
    scale_c = scale[cov_idxs]
    syn_start = pd.Timestamp("2000-01-03")
    rows: list[dict[str, Any]] = []
    t_counter = 0

    def add_row(idx: int, h: int) -> None:
        nonlocal t_counter
        scaled = (feat_vals[idx, cov_idxs] - med_c) / (scale_c + EPS)
        row: dict[str, Any] = {"id": "oil_group", "timestamp": syn_start + pd.Timedelta(weeks=t_counter)}
        for t in OIL_TARGETS:
            row[t] = float(max(float(df.loc[idx, t]), EPS))
        for j, c in enumerate(cov_cols):
            row[c] = float(scaled[j])
        row.update(step_signal_values(h))
        rows.append(row)
        t_counter += 1

    for win in selected_contexts:
        for idx in range(win.start_idx, win.origin_idx + 1):
            add_row(idx, h=0)
        for h in range(1, HORIZON + 1):
            add_row(win.origin_idx + h, h=h)

    for idx in range(origin_idx - HISTORY_LENGTH + 1, origin_idx + 1):
        add_row(idx, h=0)

    origin_scaled = (feat_vals[origin_idx, cov_idxs] - med_c) / (scale_c + EPS)
    future_rows: list[dict[str, Any]] = []
    for h in range(1, HORIZON + 1):
        row = {"id": "oil_group", "timestamp": syn_start + pd.Timedelta(weeks=t_counter + h - 1)}
        for j, c in enumerate(cov_cols):
            row[c] = float(origin_scaled[j])
        row.update(step_signal_values(h))
        future_rows.append(row)

    return pd.DataFrame(rows), pd.DataFrame(future_rows)


# ---------------------------------------------------------------------------
# 4. Rolling-origin evaluation (parallelism, GPUs and the submission are harf_runtime's job)
# ---------------------------------------------------------------------------
@dataclass
class Prepared:
    """Data every origin reads; built once in main() before the worker processes fork."""

    df: pd.DataFrame
    feat_vals: np.ndarray
    feature_cols: list[str]
    col_to_idx: dict[str, int]
    point_w: np.ndarray


DATA: Prepared | None = None


def build_inputs(origin_idx: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Chronos-2 context/future frames for one origin (pure function of origin_idx and DATA)."""
    d = DATA
    selected_contexts, mi_by_target, med, scale = retrieve_joint_contexts(
        d.df, d.feat_vals, d.feature_cols, d.point_w, origin_idx
    )
    cov_cols = choose_group_covariates(d.feature_cols, mi_by_target)
    return make_chronos_frames(
        d.df, d.feat_vals, d.col_to_idx, origin_idx, selected_contexts, cov_cols, med, scale
    )


def main() -> None:
    global DATA
    started = time.time()
    raw, folds = load_data()
    df = causal_fill_numeric(raw, BASE_VARIABLES)
    feat_df, feature_cols = build_features(df, BASE_VARIABLES)
    DATA = Prepared(
        df=df,
        feat_vals=feat_df[feature_cols].to_numpy(dtype=float),
        feature_cols=feature_cols,
        col_to_idx={c: j for j, c in enumerate(feature_cols)},
        point_w=make_point_weights(feature_cols),
    )
    preds = run_origins(build_inputs, folds, quantile=CHRONOS_QUANTILE)
    finish(df, folds, preds, started)


if __name__ == "__main__":
    main()
