"""Rolling-origin oil forecasts with causal analog retrieval and zero-shot Chronos-2.

Model logic only; data loading, per-origin parallelism, Chronos-2 on all GPUs and the submission are harf_runtime.
"""

from __future__ import annotations

import math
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
# Configuration
# ---------------------------------------------------------------------------
HISTORY_LENGTH = 16
FIXED_K = 3

POOL_SIZE = 32
ONSET_COOLDOWN = 4

VOL_RATIO_TOLERANCE = 1.25  # candidate/query volatility or range ratio that is free
VOL_PCT_LOW = 0.50  # expanding percentile of query 8w volatility: penalty starts fading
VOL_PCT_HIGH = 0.80  # penalty fully off
VOL_MATCH_CUTOFF = 0.70  # gate is off at/above this percentile (only fallback: 0.60)
VOL_MATCH_WIDTH = 0.30  # gate is fully on at/below CUTOFF - WIDTH
VOL_MATCH_TARGET_WEIGHTS = (1.5, 1.5, 1.0, 1.0)  # same order as OIL_TARGETS
VOL_MATCH_AMP_WEIGHT = 0.5
JUMP_WEEKS = 2
RETRIEVAL_STRESS_LOW = 0.65
RETRIEVAL_STRESS_HIGH = 0.78
OVX_COL = "Idx_OVX"
POINT_DECAY = 0.96
N_MI_BINS = 8
ROLLING_Z_WINDOW = 26
SLOPE_WINDOW = 4
VOL_WINDOW = 8
MAX_CHRONOS_COVARIATES = 24
FUTURE_DELTA_CLIP = 6.0
STRESS_GATE_LOW = 0.82
STRESS_GATE_HIGH = 0.94
AMP_RATIO_MIN = 0.25
AMP_RATIO_MAX = 1.00  # outside shock onset, never extrapolate analog deltas
SNR_PRIOR_VAR = 0.25
CHRONOS_QUANTILE = 0.5

# Refined products whose spread to Dubai is fed to Chronos-2 (not used by retrieval)
CRACK_PRODUCTS = [
    "Com_Petronet_Diesel_0_05pct",
    "Com_Petronet_Gasoline_95RON",
    "Com_Petronet_HSFO_380cst_3_5pct",
]

# CFTC managed-money positioning fed to Chronos-2 (not used by retrieval)
MM_MARKETS = ["Brent", "WTI"]
MM_COLS = [f"Com_{m}_MM_{s}_lag1" for m in MM_MARKETS for s in ("Long", "Short")]

# Physical oil balance fed to Chronos-2 on fully calm origins only (not used by retrieval)
BALANCE_COLS = [
    "Com_Cushing_Inv_lag1",
    "Com_USCrude_Inv_ExSPR_lag1",
    "Com_RefUtil_lag1",
    "Com_Distillate_Inv_lag1",
    "Com_Gasoline_Inv_lag1",
]

# Cross-asset cycle / uncertainty, also calm-only
CROSS_ASSET_COLS = [
    "Com_BloombergCommodity_BCOM",
    "Com_LMEX",
    "Bonds_MOVE",
    OVX_COL,
]
CALM_ONLY_COLS = BALANCE_COLS + CROSS_ASSET_COLS

# Regional crude differentials (log numerator / denominator), also calm-only
REGIONAL_SPREADS = [
    ("Com_DubaiOil", "Com_BrentCrudeOil"),
    ("Com_OmanOil", "Com_DubaiOil"),
    ("Com_BrentCrudeOil", "Com_CrudeOil"),
]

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


@dataclass(frozen=True)
class Tier:
    is_calm: bool
    is_diverse: bool
    in_cooldown: bool
    query_len: int
    onset: bool
    stress: float
    mi_cov_cols: list[str]


def build_features(
    df: pd.DataFrame, variables: list[str]
) -> tuple[pd.DataFrame, list[str]]:
    feature_data: dict[str, pd.Series] = {"dt": df["dt"]}

    def add_block(v: str, x: pd.Series, log_return: bool = True) -> None:
        ret = (
            safe_log_return(x)
            if log_return
            else pd.to_numeric(x, errors="coerce").astype(float).diff()
        )
        feature_data[f"ret__{v}"] = ret
        feature_data[f"z__{v}"] = rolling_robust_z(x, ROLLING_Z_WINDOW)
        feature_data[f"slope__{v}"] = (x - x.shift(SLOPE_WINDOW)) / float(SLOPE_WINDOW)
        feature_data[f"vol__{v}"] = ret.rolling(
            VOL_WINDOW, min_periods=max(3, VOL_WINDOW // 2)
        ).std()

    for v in variables:
        add_block(
            v, pd.to_numeric(df[v], errors="coerce").astype(float), log_return=True
        )

    # Cross-target coherence, spreads, reversal & Dubai/Oman surge reversal features (strictly causal)
    oil_logs = pd.DataFrame(
        {
            t: np.log(
                pd.to_numeric(df[t], errors="coerce").astype(float).clip(lower=EPS)
            )
            for t in OIL_TARGETS
        }
    )
    complex_log = oil_logs.mean(axis=1)
    complex_ret = complex_log.diff().fillna(0.0)
    add_block("OilComplex_LogMean", np.exp(complex_log), log_return=True)
    add_block("OilComplex_ReturnLevel", complex_ret, log_return=False)

    for t in OIL_TARGETS:
        add_block(f"OilRelLog__{t}", oil_logs[t] - complex_log, log_return=False)
        add_block(
            f"OilRelRet__{t}",
            oil_logs[t].diff().fillna(0.0) - complex_ret,
            log_return=False,
        )

    for i, left in enumerate(OIL_TARGETS):
        for right in OIL_TARGETS[i + 1 :]:
            add_block(
                f"OilSpreadLog__{left}__{right}",
                oil_logs[left] - oil_logs[right],
                log_return=False,
            )

    reversal_sources = {
        **{t: oil_logs[t] for t in OIL_TARGETS},
        "OilComplex": complex_log,
    }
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
            feature_data[f"reldrawdown8__DubaiOmanSurge__{t}__{ref_name}"] = (
                rolling_drawdown(rel, 8)
            )
            feature_data[f"reldrawdown16__DubaiOmanSurge__{t}__{ref_name}"] = (
                rolling_drawdown(rel, 16)
            )

    feat = pd.DataFrame(feature_data)
    feature_cols = [c for c in feat.columns if c != "dt"]
    feat[feature_cols] = (
        feat[feature_cols]
        .replace([np.inf, -np.inf], np.nan)
        .ffill()
        .fillna(0.0)
        .astype(float)
    )
    return feat, feature_cols


def build_crack_covariates(df: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    """Chronos-only covariates (row t uses rows <= t only), each with its 4-week change:
    log product/Dubai spread, managed-money net positioning ratio, and calm-only log
    levels (physical balance + cross-asset) and regional crude spreads (all columns
    prefixed "calm" must stay last)."""
    dubai = df["Com_DubaiOil"].where(df["Com_DubaiOil"] > 0.0)
    data: dict[str, pd.Series] = {}
    for p in CRACK_PRODUCTS:
        # Non-positive prices (including leading fills of 0) are treated as missing
        crack = np.log(df[p].where(df[p] > 0.0) / dubai).ffill()
        data[f"crack__{p}"] = crack
        data[f"crackchg4__{p}"] = crack - crack.shift(SLOPE_WINDOW)
    for m in MM_MARKETS:
        long, short = df[f"Com_{m}_MM_Long_lag1"], df[f"Com_{m}_MM_Short_lag1"]
        total = long + short
        # (L - S) / (L + S) is bounded in [-1, 1] and independent of open-interest growth
        net = ((long - short) / total.where(total > 0.0)).ffill()
        data[f"mmnet__{m}"] = net
        data[f"mmnetchg4__{m}"] = net - net.shift(SLOPE_WINDOW)
    for c in CALM_ONLY_COLS:
        level = np.log(df[c].where(df[c] > 0.0)).ffill()
        data[f"calm__{c}"] = level
        data[f"calmchg4__{c}"] = level - level.shift(SLOPE_WINDOW)
    for num, den in REGIONAL_SPREADS:
        spread = np.log(
            df[num].where(df[num] > 0.0) / df[den].where(df[den] > 0.0)
        ).ffill()
        data[f"calmspread__{num}__{den}"] = spread
        data[f"calmspreadchg4__{num}__{den}"] = spread - spread.shift(SLOPE_WINDOW)
    out = pd.DataFrame(data).fillna(0.0)
    return out.to_numpy(dtype=float), list(out.columns)


def crude_window_stats(df: pd.DataFrame) -> np.ndarray:
    """(2, T): crude-complex mean return std and log-price range over rows [i-7..i]."""
    logp = np.log(df[OIL_TARGETS].clip(lower=EPS))
    vol = logp.diff().rolling(VOL_WINDOW - 1).std().mean(axis=1, skipna=False)
    window = logp.rolling(VOL_WINDOW)
    amp = (window.max() - window.min()).mean(axis=1, skipna=False)
    return np.stack([vol.to_numpy(dtype=float), amp.to_numpy(dtype=float)])


def vol_match_state(df: pd.DataFrame) -> np.ndarray:
    """(3, T), row i uses rows <= i only: target-weighted log std of the last 8 log returns,
    target-weighted log of (8-week price range / last price), and the largest 2-week
    |log return| across the crudes."""
    price = df[OIL_TARGETS].clip(lower=EPS)
    logp = np.log(price)
    sigma = logp.diff().rolling(VOL_WINDOW).std()
    window = price.rolling(VOL_WINDOW)
    amp = (window.max() - window.min()) / price
    w = np.asarray(VOL_MATCH_TARGET_WEIGHTS) / sum(VOL_MATCH_TARGET_WEIGHTS)
    log_sigma = (np.log(sigma + EPS) * w).sum(axis=1, skipna=False)
    log_amp = (np.log(amp + EPS) * w).sum(axis=1, skipna=False)
    jump = (logp - logp.shift(JUMP_WEEKS)).abs().max(axis=1)
    return np.stack([s.to_numpy(dtype=float) for s in (log_sigma, log_amp, jump)])


def path_signature(df: pd.DataFrame, idxs: np.ndarray) -> np.ndarray:
    """(N, 8*4 + 2): target-weighted log-price path over the 8 weeks before each index,
    relative to that index, plus the 4-week change of log Dubai/Brent and Oman/Brent.
    Raw log units (no per-window scaling), so amplitude is kept. Rows <= max(idxs) only.
    """
    idxs = np.asarray(idxs)
    assert idxs.min() >= VOL_WINDOW, "path window starts before the data"
    price = df[OIL_TARGETS].iloc[: idxs.max() + 1].clip(lower=EPS)
    logp = np.log(price.to_numpy(dtype=float))
    lagged = idxs[:, None] - np.arange(1, VOL_WINDOW + 1)
    paths = (logp[lagged] - logp[idxs][:, None, :]) * np.sqrt(VOL_MATCH_TARGET_WEIGHTS)
    spread = logp[:, :2] - logp[:, [2]]  # OIL_TARGETS order: Dubai, Oman, Brent
    spread_chg = spread[idxs] - spread[idxs - SLOPE_WINDOW]
    return np.concatenate([paths.reshape(len(idxs), -1), spread_chg], axis=1)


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
    y = np.log(
        np.clip(prices[HORIZON : max_i + HORIZON + 1], EPS, None)
        / np.clip(prices[: max_i + 1], EPS, None)
    )
    weights: dict[str, float] = {}
    for j, c in enumerate(feature_cols):
        if is_target_feature(c, target):
            weights[c] = 1.0
        else:
            weights[c] = discrete_mi(feat_vals[: max_i + 1, j], y, N_MI_BINS)

    max_score = max(
        (v for c, v in weights.items() if not is_target_feature(c, target)), default=0.0
    )
    for c in feature_cols:
        if not is_target_feature(c, target):
            weights[c] = (
                0.1 if max_score <= EPS else float(weights[c] / (max_score + EPS))
            )
    return weights


def make_causal_scaler(
    feat_vals: np.ndarray, origin_idx: int
) -> tuple[np.ndarray, np.ndarray]:
    hist = feat_vals[: origin_idx + 1]
    med = np.nanmedian(hist, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    q75 = np.nanpercentile(hist, 75, axis=0)
    q25 = np.nanpercentile(hist, 25, axis=0)
    iqr = q75 - q25
    std = np.nanstd(hist, axis=0, ddof=1)
    scale = np.where(
        (np.isfinite(iqr)) & (iqr > 0.0),
        iqr,
        np.where((np.isfinite(std)) & (std > 0.0), std, 1.0),
    )
    return med, scale


def make_point_weights(feature_cols: list[str]) -> np.ndarray:
    total_len = HISTORY_LENGTH + HORIZON
    w = np.zeros((total_len, len(feature_cols)), dtype=float)
    for t in range(HISTORY_LENGTH):
        w[t, :] = POINT_DECAY ** (HISTORY_LENGTH - 1 - t)
    allowed_mask = np.array(
        [1.0 if allowed_future_feature(c) else 0.0 for c in feature_cols], dtype=float
    )
    w[HISTORY_LENGTH:, :] = allowed_mask[None, :]
    return w


def compute_causal_stress_score(
    feat_vals: np.ndarray,
    col_to_idx: dict[str, int],
    origin_idx: int,
    med: np.ndarray,
    scale: np.ndarray,
    cov_idxs: list[int],
) -> float:
    """Oil-stress score in [0, 1]: expanding percentile ranks at origin_idx (history <= origin_idx only)."""
    if origin_idx < 10:
        return 0.0

    def pct_rank(x: np.ndarray) -> float:
        return float(np.mean(x <= x[-1]))

    hist = feat_vals[: origin_idx + 1]
    hist_z = np.clip(
        (hist[:, cov_idxs] - med[cov_idxs]) / (scale[cov_idxs] + EPS),
        -FUTURE_DELTA_CLIP,
        FUTURE_DELTA_CLIP,
    )
    p_cov = pct_rank(np.sqrt(np.mean(hist_z**2, axis=1)))
    vol_j = col_to_idx.get("vol__OilComplex_LogMean")
    r4_j = col_to_idx.get("ret4__Reversal__OilComplex")
    p_vol = p_cov if vol_j is None else pct_rank(hist[:, vol_j])
    p_r4 = p_cov if r4_j is None else pct_rank(np.abs(hist[:, r4_j]))
    return 0.40 * p_vol + 0.30 * p_r4 + 0.30 * p_cov


def fade_out(p: float, low: float, high: float) -> float:
    """1.0 at or below `low`, 0.0 at or above `high`, linear in between."""
    return 1.0 - float(np.clip((p - low) / (high - low), 0.0, 1.0))


def is_shock_onset(
    df: pd.DataFrame,
    feat_vals: np.ndarray,
    col_to_idx: dict[str, int],
    origin_idx: int,
) -> bool:
    """Crude complex and OVX both at their 8-week highs (rows <= origin_idx only)."""
    ovx = df[OVX_COL].to_numpy(dtype=float)[
        origin_idx - VOL_WINDOW + 1 : origin_idx + 1
    ]
    drawdown = feat_vals[origin_idx, col_to_idx["drawdown8__Reversal__OilComplex"]]
    return bool(ovx[-1] >= ovx.max() and drawdown >= 0.0)


def retrieve_joint_contexts(
    df: pd.DataFrame,
    feat_vals: np.ndarray,
    feature_cols: list[str],
    point_w: np.ndarray,
    origin_idx: int,
) -> tuple[
    list[KBWindow],
    np.ndarray,
    np.ndarray,
    Tier,
]:
    med, scale = make_causal_scaler(feat_vals, origin_idx)
    scaled_all = (feat_vals[: origin_idx + 1] - med[None, :]) / (scale[None, :] + EPS)

    # Build per-target unified weights and query matrices
    allowed_mask = np.array(
        [allowed_future_feature(c) for c in feature_cols], dtype=bool
    )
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
    mean_shape = np.zeros(m, dtype=float)

    for sw, qw, qn in zip(sqrt_w_list, q_weighted_list, q_norms):
        cw = (cand_tensor * sw[None, :, :]).reshape(m, -1)
        c_norms = np.linalg.norm(cw, axis=1)
        sims = (cw @ qw) / (qn * c_norms + EPS)
        mean_shape += sims

    mean_shape /= len(OIL_TARGETS)

    # Re-rank the cosine shape pool by regime match and episode diversity (data <= origin_idx only).
    # All penalties fade to zero under stress, so scarce shock analogs are not evicted.
    col_to_idx = {c: j for j, c in enumerate(feature_cols)}
    onset_now = is_shock_onset(df, feat_vals, col_to_idx, origin_idx)
    onset = onset_now or any(
        is_shock_onset(df, feat_vals, col_to_idx, i)
        for i in range(origin_idx - ONSET_COOLDOWN, origin_idx)
    )
    mi_cov_cols = choose_group_covariates(feature_cols, mi_by_target)
    cov_idxs = [col_to_idx[c] for c in mi_cov_cols]
    p_stress = compute_causal_stress_score(
        feat_vals, col_to_idx, origin_idx, med, scale, cov_idxs
    )
    calm_gate = fade_out(p_stress, RETRIEVAL_STRESS_LOW, RETRIEVAL_STRESS_HIGH)
    # Causal query amplitude (rows <= origin_idx), also used by volatility matching below
    state = vol_match_state(df.iloc[: origin_idx + 1])
    p_sigma = float(np.mean(state[0, VOL_WINDOW:] <= state[0, origin_idx]))
    p_jump = float(np.mean(state[2, JUMP_WEEKS:] <= state[2, origin_idx]))
    p_amp = max(p_sigma, p_jump)
    if onset and calm_gate == 1.0:
        calm_gate = 0.0
    is_calm = calm_gate == 1.0
    diverse = not is_calm and not onset
    price_vals = (
        df[OIL_TARGETS].iloc[: origin_idx + 1].mean(axis=1).to_numpy(dtype=float)
    )

    # Calm and diverse origins show a longer query history, so analogs must end before it
    query_len = 48 if is_calm else (32 if diverse else HISTORY_LENGTH)
    n_causal = origin_idx - query_len - HORIZON - min_cand + 1
    if n_causal < 1:
        raise RuntimeError(f"No causal KB windows for origin_idx={origin_idx}")
    cosine_order = np.argsort(-mean_shape[:n_causal], kind="mergesort")
    pool_idxs = cosine_order[:POOL_SIZE]
    shape_base = mean_shape
    # While the onset is at the origin, cosine finds the surge-start analogs. After it, an
    # extreme path carries the surge-then-turn shape, so only then is amplitude matched
    if onset and not onset_now and p_amp >= VOL_MATCH_CUTOFF:
        sig = path_signature(df, np.append(cand_origins[:n_causal], origin_idx))
        path_dist = np.linalg.norm(sig[:-1] - sig[-1], axis=1)
        cos_rank = pd.Series(mean_shape[:n_causal]).rank(pct=True).to_numpy()
        mag_rank = pd.Series(-path_dist).rank(pct=True).to_numpy()
        shape_base = 0.5 * cos_rank + 0.5 * mag_rank
        pool_idxs = np.argsort(-shape_base, kind="mergesort")[:POOL_SIZE]
    pool_origins = np.asarray(cand_origins)[pool_idxs]

    # Asymmetric 8-week volatility/range penalty: only analogs wilder than the query pay
    stats = crude_window_stats(df.iloc[: origin_idx + 1])
    p_vol8 = float(np.mean(stats[0, VOL_WINDOW - 1 :] <= stats[0, origin_idx]))
    vol_gate = calm_gate * fade_out(p_vol8, VOL_PCT_LOW, VOL_PCT_HIGH)
    log_ratio = np.log((stats[:, pool_origins] + EPS) / (stats[:, [origin_idx]] + EPS))
    vol_excess = np.clip(log_ratio - math.log(VOL_RATIO_TOLERANCE), 0.0, 2.0).mean(
        axis=0
    )

    level_gap = np.minimum(
        np.abs(
            np.log((price_vals[pool_origins] + EPS) / (price_vals[origin_idx] + EPS))
        ),
        1.5,
    )
    base_score = (
        shape_base[pool_idxs]
        - vol_gate * 0.12 * vol_excess
        - calm_gate * 0.04 * level_gap
    )

    # Two-sided volatility matching for calm queries (data <= origin_idx only).
    # lam is zero whenever calm_gate is zero, so the stressed path is untouched.
    lam = calm_gate * fade_out(
        p_amp, VOL_MATCH_CUTOFF - VOL_MATCH_WIDTH, VOL_MATCH_CUTOFF
    )
    score = base_score
    blend = 0.5 * lam
    if blend > 0.0:
        gap = np.abs(state[:2, pool_origins] - state[:2, [origin_idx]])
        vol_sim = -(gap[0] + VOL_MATCH_AMP_WEIGHT * gap[1])
        score = (1.0 - blend) * pd.Series(base_score).rank(pct=True).to_numpy()
        score += blend * pd.Series(vol_sim).rank(pct=True).to_numpy()

    k = 1 if is_calm else FIXED_K
    picks = np.argsort(-score, kind="stable")[:k]
    selected: list[KBWindow] = []
    for best in picks:
        oi = int(pool_origins[best])
        selected.append(
            KBWindow(
                start_idx=oi - HISTORY_LENGTH + 1,
                origin_idx=oi,
                end_idx=oi + HORIZON,
            )
        )
    tier = Tier(
        is_calm=is_calm,
        is_diverse=diverse,
        in_cooldown=onset,
        query_len=query_len,
        onset=onset_now,
        stress=p_stress,
        mi_cov_cols=mi_cov_cols,
    )
    return selected, med, scale, tier


def choose_group_covariates(
    feature_cols: list[str],
    mi_by_target: dict[str, dict[str, float]],
) -> list[str]:
    covs = [c for c in feature_cols if allowed_future_feature(c)]
    group_mi = {
        c: float(np.mean([mi_by_target[t].get(c, 0.0) for t in OIL_TARGETS]))
        for c in covs
    }
    return sorted(covs, key=lambda c: group_mi[c], reverse=True)[
        :MAX_CHRONOS_COVARIATES
    ]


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
    crack_vals: np.ndarray,
    crack_cols: list[str],
    tier: Tier,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    is_calm = tier.is_calm
    is_diverse = tier.is_diverse
    in_cooldown = tier.in_cooldown
    query_len = tier.query_len
    cov_idxs = [col_to_idx[c] for c in cov_cols]
    med_c = med[cov_idxs]
    scale_c = scale[cov_idxs]
    # Truncated at origin_idx, so no later row is reachable
    crack_med, crack_scale = make_causal_scaler(crack_vals, origin_idx)
    crack_z = np.clip(
        (crack_vals[: origin_idx + 1] - crack_med) / (crack_scale + EPS),
        -FUTURE_DELTA_CLIP,
        FUTURE_DELTA_CLIP,
    )
    assert all(
        win.end_idx < origin_idx - query_len + 1 for win in selected_contexts
    ), "analog leakage"
    # Other stressed origins drop the trailing calm-only columns, so that data never
    # reaches them
    use_calm = is_calm or is_diverse
    if not use_calm:
        n_keep = sum(not c.startswith("calm") for c in crack_cols)
        crack_cols, crack_z = crack_cols[:n_keep], crack_z[:, :n_keep]
    assert (
        any(c.startswith("calm") for c in crack_cols) == use_calm
    ), "calm-only covariate gating"
    assert not (is_diverse and in_cooldown), "diverse origin inside onset cooldown"
    syn_start = pd.Timestamp("2000-01-03")
    rows: list[dict[str, Any]] = []
    t_counter = 0

    def add_row(idx: int, h: int) -> None:
        nonlocal t_counter
        scaled = (feat_vals[idx, cov_idxs] - med_c) / (scale_c + EPS)
        row: dict[str, Any] = {
            "id": "oil_group",
            "timestamp": syn_start + pd.Timedelta(weeks=t_counter),
        }
        for t in OIL_TARGETS:
            row[t] = float(max(float(df.loc[idx, t]), EPS))
        for j, c in enumerate(cov_cols):
            row[c] = float(scaled[j])
        row.update(zip(crack_cols, crack_z[idx]))
        row.update(step_signal_values(h))
        rows.append(row)
        t_counter += 1

    for win in selected_contexts:
        for idx in range(win.start_idx, win.origin_idx + 1):
            add_row(idx, h=0)
        for h in range(1, HORIZON + 1):
            add_row(win.origin_idx + h, h=h)

    for idx in range(origin_idx - query_len + 1, origin_idx + 1):
        add_row(idx, h=0)

    origin_scaled = (feat_vals[origin_idx, cov_idxs] - med_c) / (scale_c + EPS)

    # Tail gate for future-covariate projection (same causal stress axis as retrieval)
    vol_j = col_to_idx.get("vol__OilComplex_LogMean")
    p_stress = tier.stress
    stress_gate = float(
        np.clip(
            (p_stress - STRESS_GATE_LOW) / (STRESS_GATE_HIGH - STRESS_GATE_LOW),
            0.0,
            1.0,
        )
    )
    # p_stress lags a surge, so a recent causal shock onset opens the gate instead
    if in_cooldown:
        stress_gate = 1.0
    assert 0.0 <= stress_gate <= 1.0, "stress gate out of range"

    # Give every retrieved analog equal weight.
    count = len(selected_contexts)
    analog_w = np.full(count, 1.0 / count)
    deltas = np.stack(
        [  # (K, H, C)
            feat_vals[win.origin_idx + 1 : win.origin_idx + HORIZON + 1][:, cov_idxs]
            - feat_vals[win.origin_idx, cov_idxs]
            for win in selected_contexts
        ]
    )
    # Match each analog's amplitude to the query's volatility (cosine retrieval is scale-invariant).
    # Only a shock onset may extrapolate beyond the analog's observed amplitude.
    amp_ratio = np.ones(len(selected_contexts))
    if vol_j is not None:
        vol_k = feat_vals[[win.origin_idx for win in selected_contexts], vol_j]
        amp_max = 1.5 if tier.onset else AMP_RATIO_MAX
        amp_ratio = np.clip(
            feat_vals[origin_idx, vol_j] / (vol_k + EPS), AMP_RATIO_MIN, amp_max
        )
    deltas = np.clip(
        deltas / (scale_c + EPS) * amp_ratio[:, None, None],
        -FUTURE_DELTA_CLIP,
        FUTURE_DELTA_CLIP,
    )
    # Consensus SNR shrinkage: damp (horizon, covariate) cells where the analogs disagree
    mu = np.tensordot(analog_w, deltas, axes=1)  # (H, C)
    var = np.tensordot(analog_w, (deltas - mu) ** 2, axes=1)
    agg_delta = np.nan_to_num((mu**2 / (mu**2 + var + SNR_PRIOR_VAR)) * mu)
    future_cov = origin_scaled[None, :] + stress_gate * agg_delta
    assert np.isfinite(future_cov).all(), "non-finite future covariates"

    future_rows: list[dict[str, Any]] = []
    for h in range(1, HORIZON + 1):
        row = {
            "id": "oil_group",
            "timestamp": syn_start + pd.Timedelta(weeks=t_counter + h - 1),
        }
        for j, c in enumerate(cov_cols):
            row[c] = float(future_cov[h - 1, j])
        row.update(zip(crack_cols, crack_z[origin_idx]))
        row.update(step_signal_values(h))
        future_rows.append(row)

    future_df = pd.DataFrame(future_rows)
    return pd.DataFrame(rows), future_df


# ---------------------------------------------------------------------------
# 4. Main Rolling-Origin Evaluation & Submission Export
# ---------------------------------------------------------------------------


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
    crack_vals: np.ndarray
    crack_cols: list[str]


DATA: Prepared | None = None


def build_inputs(origin_idx: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Chronos-2 context/future frames for one origin (pure function of origin_idx and DATA)."""
    d = DATA
    selected_contexts, med, scale, tier = retrieve_joint_contexts(
        d.df, d.feat_vals, d.feature_cols, d.point_w, origin_idx
    )
    context_df, future_df = make_chronos_frames(
        d.df,
        d.feat_vals,
        d.col_to_idx,
        origin_idx,
        selected_contexts,
        tier.mi_cov_cols,
        med,
        scale,
        d.crack_vals,
        d.crack_cols,
        tier,
    )
    assert (
        len(context_df)
        == len(selected_contexts) * (HISTORY_LENGTH + HORIZON) + tier.query_len
    )
    assert np.isfinite(
        future_df.drop(columns=["id", "timestamp"]).to_numpy()
    ).all(), "nonfinite future inputs"
    return context_df, future_df


def main() -> None:
    global DATA
    started = time.time()
    raw, folds = load_data()
    # OVX is filled for the retrieval and onset gates; crack products, positioning and the
    # calm-only series for Chronos covariates; none of them joins the retrieval feature set
    df = causal_fill_numeric(
        raw, BASE_VARIABLES + CRACK_PRODUCTS + MM_COLS + CALM_ONLY_COLS
    )
    feat_df, feature_cols = build_features(df, BASE_VARIABLES)
    crack_vals, crack_cols = build_crack_covariates(df)
    DATA = Prepared(
        df=df,
        feat_vals=feat_df[feature_cols].to_numpy(dtype=float),
        feature_cols=feature_cols,
        col_to_idx={c: j for j, c in enumerate(feature_cols)},
        point_w=make_point_weights(feature_cols),
        crack_vals=crack_vals,
        crack_cols=crack_cols,
    )
    preds = run_origins(build_inputs, folds, quantile=CHRONOS_QUANTILE)
    finish(df, folds, preds, started)


if __name__ == "__main__":
    main()
