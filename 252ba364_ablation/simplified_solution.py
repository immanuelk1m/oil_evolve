"""HARF node 252ba364_slim: node 252ba364 with every arm removed that its pre-2023 validation does not need.

Find the ACTIVE_K past 16-week episodes most similar to the last 16 weeks, put each one (with the 4 weeks that followed
it) before the last 32 weeks, and let Chronos-2 continue the four oil prices with the covariates held at their last value.
"""
import time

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

HISTORY, QUERY_HISTORY, SHORT_HISTORY = 16, 32, 6
VOL_WINDOW, CHANGE_WINDOW, ROBUST_WINDOW, MI_BINS = 8, 4, 26, 8
ACTIVE_K, COVARIATE_COUNT = 3, 24
POINT_DECAY = 0.96
SHORT_SHAPE_WEIGHT, PRICE_GAP_WEIGHT = 0.20, 0.04
BASE = [
    *OIL_TARGETS,
    "Com_Petronet_Kerosene",
    "Com_Petronet_HSFO_180cst_3_5pct",
    "Com_Petronet_Naphtha",
    "Com_Petronet_Gasoline_92RON",
]
DATA = None  # (prices, features), set once in main() and inherited by the workers


def make_features(df):
    features = {}

    def block(name, level, ret):
        features[f"ret__{name}"] = ret
        features[f"z__{name}"] = rolling_robust_z(level, ROBUST_WINDOW)
        features[f"slope__{name}"] = level.diff(CHANGE_WINDOW) / CHANGE_WINDOW
        features[f"vol__{name}"] = ret.rolling(VOL_WINDOW, min_periods=4).std()

    logs = np.log(df[OIL_TARGETS])
    complex_log = logs.mean(axis=1)
    for name in BASE:
        block(name, df[name], safe_log_return(df[name]))
    for target in OIL_TARGETS:
        level = logs[target].diff().fillna(0.0) - complex_log.diff().fillna(0.0)
        block(f"OilRelRet__{target}", level, level.diff())
    for i, left in enumerate(OIL_TARGETS):
        for right in OIL_TARGETS[i + 1 :]:
            level = logs[left] - logs[right]
            block(f"OilSpreadLog__{left}__{right}", level, level.diff())
    for name, level in {**logs, "OilComplex": complex_log}.items():
        ret4, ret8 = level.diff(CHANGE_WINDOW), level.diff(VOL_WINDOW)
        features[f"ret4__Reversal__{name}"] = ret4
        features[f"ret8__Reversal__{name}"] = ret8
        features[f"accel4_8__Reversal__{name}"] = ret4 - ret8
        features[f"drawdown8__Reversal__{name}"] = rolling_drawdown(level, VOL_WINDOW)
    return pd.DataFrame(features).ffill().fillna(0.0)


def mi_weights(values, names, log_price):
    """Mean over the oils of each feature's mutual information with the oil's next 4-week return (the oil's own
    features count 1), and which features belong to no oil."""
    past, outcomes = values[:-HORIZON], log_price[HORIZON:] - log_price[:-HORIZON]
    series = np.array([name.split("__", 1)[1] for name in names])
    weights = []
    for target, outcome in zip(OIL_TARGETS, outcomes.T):
        own = series == target
        scores = np.array([0.0 if o else discrete_mi(x, outcome, MI_BINS) for x, o in zip(past.T, own)])
        weights.append(np.where(own, 1.0, scores / (scores.max() + EPS)))
    return np.mean(weights, axis=0), ~np.isin(series, OIL_TARGETS)


def similarity(episodes, query, weight):
    root = np.sqrt(weight)
    flat, reference = (episodes * root).reshape(len(episodes), -1), (query * root).ravel()
    return flat @ reference / (np.linalg.norm(flat, axis=1) * np.linalg.norm(reference) + EPS)


def retrieve(scaled, price, mi):
    """Last weeks of the ACTIVE_K most similar episodes, at least HORIZON weeks apart."""
    t = len(scaled) - 1
    ends = np.arange(HISTORY - 1, t - QUERY_HISTORY + 1 - HORIZON)
    episodes = scaled[ends[:, None] + np.arange(1 - HISTORY, 1)]
    query = scaled[-HISTORY:]
    weight = POINT_DECAY ** np.arange(HISTORY - 1, -1, -1)[:, None] * mi
    shape = (1.0 - SHORT_SHAPE_WEIGHT) * similarity(episodes, query, weight)
    shape += SHORT_SHAPE_WEIGHT * similarity(
        episodes[:, -SHORT_HISTORY:], query[-SHORT_HISTORY:], weight[-SHORT_HISTORY:]
    )
    # Chronos-2 sees the analogs in raw USD: prefer a similar price level.
    level = np.log(price.mean(axis=1))
    shape -= PRICE_GAP_WEIGHT * np.abs(level[ends] - level[t])
    picks = []
    for end in ends[np.argsort(-shape, kind="stable")]:
        if all(abs(end - other) >= HORIZON for other in picks):
            picks.append(end)
        if len(picks) == ACTIVE_K:
            break
    return np.array(picks)


def build_inputs(origin_idx):
    price, features = (x.iloc[: origin_idx + 1].to_numpy() for x in DATA)
    names = DATA[1].columns
    low, median, high = np.percentile(features, [25, 50, 75], axis=0)
    scaled = (features - median) / (high - low + EPS)
    mi, usable = mi_weights(features, names, np.log(price))
    cov = np.argsort(-np.where(usable, mi, -np.inf), kind="stable")[:COVARIATE_COUNT]
    ends = retrieve(scaled, price, mi)

    analog_rows = ends[:, None] + np.arange(1 - HISTORY, HORIZON + 1)
    rows = np.r_[analog_rows.ravel(), np.arange(origin_idx + 1 - QUERY_HISTORY, origin_idx + 1)]
    dates = pd.date_range("2000-01-03", periods=len(rows) + HORIZON, freq="W-MON")
    covariates = pd.DataFrame(
        np.vstack([scaled[rows][:, cov], np.tile(scaled[-1, cov], (HORIZON, 1))]), columns=names[cov]
    )
    covariates.insert(0, "timestamp", dates)
    covariates.insert(0, "id", "oil_group")
    context, future = covariates.iloc[: len(rows)].copy(), covariates.iloc[len(rows) :]
    for offset, name in enumerate(OIL_TARGETS):
        context.insert(2 + offset, name, price[rows, offset])
    return context, future.reset_index(drop=True)


def main():
    global DATA
    started = time.time()
    raw, folds = load_data()
    df = causal_fill_numeric(raw, BASE)
    DATA = df[OIL_TARGETS], make_features(df)
    finish(df, folds, run_origins(build_inputs, folds), started)


if __name__ == "__main__":
    main()
