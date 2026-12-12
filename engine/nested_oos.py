"""Causal reference forecasts and deterministic scoring for five sealed validation blocks."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from harf_runtime import START_DATE
from harf_runtime import constants as C

KEY = ["origin_date", "target", "horizon"]
MEASURES = ("MAE_full", "MSE_full", "MAE_volatile", "MSE_volatile", "MAE_stable", "MSE_stable")
L6_KEYS = ("MAE_full", "RMSE_full", "MAE_volatile", "RMSE_volatile", "MAE_stable", "RMSE_stable")
BLOCKS = C.PRE2023_BLOCKS
FOLDS = C.NESTED_FOLDS
WINDOW_GUARDRAIL_TOL = 1.02
SOFT_PENALTY_WEIGHT = 0.25
_IS_GUARDRAILS = ("RMSE_full", "MAE_volatile", "RMSE_volatile", "MAE_stable")
_SCALE_FLOOR = 1e-8


def _panel(df: pd.DataFrame, folds: pd.DataFrame) -> tuple[pd.DatetimeIndex, pd.DataFrame, np.ndarray]:
    """Align fold indices to the weekly panel and reject an unsealed or misaligned input."""
    panel = df.assign(dt=pd.to_datetime(df["dt"])).sort_values("dt").reset_index(drop=True)
    dates = pd.DatetimeIndex(panel["dt"])
    if dates.hasnans or not dates.is_unique or dates.empty or dates[-1] > pd.Timestamp(C.VAL_FIRST_EVAL):
        raise ValueError("Expected unique, valid panel dates through the sealed cutoff.")

    fold_dates = pd.DatetimeIndex(pd.to_datetime(folds["origin_dt"]))
    if len(fold_dates) != C.VAL260_ORIGINS or (fold_dates[0], fold_dates[-1]) != (
        pd.Timestamp(C.VAL260_START), pd.Timestamp(C.VAL260_END)
    ):
        raise ValueError("Expected the complete nested validation fold table in origin order.")

    runtime_start = dates.searchsorted(pd.Timestamp(START_DATE))
    origins = folds["origin_idx"].to_numpy(dtype=int) + runtime_start
    if (origins[0] < C.HORIZON or origins[-1] + C.HORIZON >= len(dates)
            or not np.all(np.diff(origins) == 1) or not dates[origins].equals(fold_dates)):
        raise ValueError("Fold origins and their forecast horizons must align to the sealed panel.")
    return dates, panel.loc[:, list(C.OIL_TARGETS)].astype(float), origins


def _leader_volatility(values: np.ndarray, origins: np.ndarray) -> np.ndarray:
    """Apply the leaderboard's log-ratio arithmetic and linear interpolation on the cut panel."""
    masks = []
    for target in values.T:
        prices = np.maximum(target, 1e-12).tolist()
        moves = [abs(math.log(end / start)) for start, end in zip(prices, prices[C.HORIZON:])]
        ordered = sorted(moves)
        position = 0.90 * (len(ordered) - 1)
        i = int(position)
        limit = ordered[i] + (position - i) * (ordered[min(i + 1, len(ordered) - 1)] - ordered[i])
        masks.append(np.asarray(moves)[origins] > limit)
    return np.column_stack(masks)


def build_val260_grid(df: pd.DataFrame, folds: pd.DataFrame) -> pd.DataFrame:
    """Build the truth grid in fold, target, horizon order with two volatility definitions.

    Each block's cutoff uses only moves realized by the block's first origin. The leader
    mask for the last block uses the entire cut panel, matching the val52 leaderboard.
    """
    dates, prices, origins = _panel(df, folds)
    values = prices.to_numpy()
    horizons = np.arange(1, C.HORIZON + 1)
    logs = np.log(np.maximum(values, 1e-12))
    moves = np.abs(logs[C.HORIZON:] - logs[:-C.HORIZON])
    realized_dates = dates[C.HORIZON:]

    volatile = np.zeros((len(origins), len(C.OIL_TARGETS)), dtype=bool)
    leader_volatile = np.zeros_like(volatile)
    for i in range(len(BLOCKS)):
        rows = slice(i * C.BLOCK_ORIGINS, (i + 1) * C.BLOCK_ORIGINS)
        known_moves = moves[realized_dates <= dates[origins[rows.start]]]
        volatile[rows] = moves[origins[rows]] > np.quantile(known_moves, 0.90, axis=0)

    val52 = slice(C.PRE208_ORIGINS, None)
    leader_volatile[val52] = _leader_volatility(values, origins[val52])
    index = pd.MultiIndex.from_product([dates[origins].strftime("%Y-%m-%d"), C.OIL_TARGETS, horizons], names=KEY)
    rows_per_origin = len(C.OIL_TARGETS) * C.HORIZON
    block_labels = np.repeat(BLOCKS, C.BLOCK_ORIGINS * rows_per_origin)
    return pd.DataFrame({
        "origin_price": np.repeat(values[origins].ravel(), C.HORIZON),
        "actual": values[origins[:, None] + horizons].transpose(0, 2, 1).ravel(),
        "maturity_date": np.repeat(dates[origins + C.HORIZON].to_numpy(), rows_per_origin),
        "block": block_labels,
        "window": np.where(block_labels == BLOCKS[-1], "val52", "pre208"),
        "volatile": np.repeat(volatile.ravel(), C.HORIZON),
        "volatile_leader_val52": np.repeat(leader_volatile.ravel(), C.HORIZON),
    }, index=index)


def score_6metrics(pred: np.ndarray, actual: np.ndarray, volatile: np.ndarray) -> dict[str, float]:
    """Return leaderboard MAE/MSE and the corresponding RMSE for each regime."""
    error = np.asarray(pred, dtype=float) - np.asarray(actual, dtype=float)
    volatile = np.asarray(volatile, dtype=bool)
    scores = {}
    for name, errors in (("full", error), ("volatile", error[volatile]), ("stable", error[~volatile])):
        mae = float(np.abs(errors).mean()) if errors.size else math.nan
        mse = float(np.square(errors).mean()) if errors.size else math.nan
        scores.update({f"MAE_{name}": mae, f"MSE_{name}": mse, f"RMSE_{name}": math.sqrt(mse)})
    return scores


def build_reference_predictions(df: pd.DataFrame, folds: pd.DataFrame) -> dict[str, np.ndarray]:
    """Repeat each causal point forecast across horizons in truth-grid order."""
    _, prices, origins = _panel(df, folds)
    series = {
        "Naive": prices,
        "MA4": prices.rolling(4).mean(),
        "MA8": prices.rolling(8).mean(),
        "EMA4": prices.ewm(alpha=0.5, adjust=False).mean(),
    }
    return {name: np.repeat(values.to_numpy()[origins].ravel(), C.HORIZON) for name, values in series.items()}


def leader_mean_rank(target_scores: dict[str, float], cohort_scores: dict[str, dict[str, float]]) -> float:
    """Average competition rank over the six leaderboard measures with tolerant ties."""
    ranks = [1 + sum(other[m] < target_scores[m] - 1e-12 for other in cohort_scores.values()) for m in MEASURES]
    return sum(ranks) / len(MEASURES)


def scale_normalized_l6(scores: dict[str, float], seed_scores: dict[str, float]) -> float:
    """Average the finite MAE/RMSE ratios, with the seed as the unit score."""
    pairs = [(scores[k], seed_scores[k]) for k in L6_KEYS
             if math.isfinite(scores[k]) and math.isfinite(seed_scores[k])]
    if all(value == seed for value, seed in pairs):
        return 1.0
    return sum(value / max(seed, _SCALE_FLOOR) for value, seed in pairs) / len(pairs)


def relative_excess(value: float, baseline: float, limit: float) -> float:
    """Return the excess beyond a guardrail in units of its baseline error."""
    return max(0.0, value - limit) / max(baseline, _SCALE_FLOOR)


def _prediction(pred: np.ndarray, grid: pd.DataFrame) -> np.ndarray:
    values = np.asarray(pred, dtype=float)
    if values.shape != (len(grid),):
        raise ValueError(f"Expected {len(grid)} predictions aligned to the truth grid, got shape {values.shape}.")
    return values


def _slice_scores(pred: np.ndarray, grid: pd.DataFrame, mask: np.ndarray) -> dict[str, float]:
    return score_6metrics(pred[mask], grid["actual"].to_numpy()[mask], grid["volatile"].to_numpy()[mask])


def _matured_mask(grid: pd.DataFrame, is_blocks: tuple[str, ...], oos_mask: np.ndarray) -> np.ndarray:
    first_oos = pd.Timestamp(grid.index.get_level_values("origin_date")[oos_mask].min())
    return grid["block"].isin(is_blocks).to_numpy() & (grid["maturity_date"] <= first_oos).to_numpy()


def _ranked_scores(pred: np.ndarray, grid: pd.DataFrame, mask: np.ndarray,
                   cohort: dict[str, np.ndarray]) -> dict[str, float]:
    scores = _slice_scores(pred, grid, mask)
    cohort_scores = {name: _slice_scores(values, grid, mask) for name, values in cohort.items()}
    return {**scores, "l6": scale_normalized_l6(scores, cohort_scores["Seed"]),
            "mean_rank": leader_mean_rank(scores, cohort_scores)}


def _fold_stats(in_sample: dict[str, float], oos: dict[str, float]) -> dict[str, float]:
    return {
        "is_l6": in_sample["l6"], "oos_l6": oos["l6"],
        "is_mean_rank": in_sample["mean_rank"], "oos_mean_rank": oos["mean_rank"],
        "l6_degradation": max(0.0, oos["l6"] - in_sample["l6"]),
        "rank_degradation": max(0.0, oos["mean_rank"] - in_sample["mean_rank"]),
    }


def _fold_means(folds: dict[str, dict], keys: tuple[str, ...]) -> dict[str, float]:
    return {key: sum(fold[key] for fold in folds.values()) / len(folds) for key in keys}


def _json_scores(scores: dict[str, float]) -> dict[str, float | None]:
    return {key: value if math.isfinite(value) else None for key, value in scores.items()}


def evaluate_nested_transfer(
    pred: np.ndarray,
    grid: pd.DataFrame,
    *,
    seed_pred: np.ndarray | None = None,
    ref_preds: dict[str, np.ndarray] | None = None,
    df: pd.DataFrame | None = None,
    folds: pd.DataFrame | None = None,
    complexity_excess: float = 0.0,
) -> dict[str, Any]:
    """Score blocks, windows and expanding folds against one fixed reference cohort.

    Seed belongs to the cohort for every target, including when it is the target itself.
    A self-tie adds nothing to rank. Any metric where Seed strictly beats the candidate
    increases its rank by one. Both use the same rank normalization denominator.
    Undefined regime metrics become null in the JSON report.
    """
    pred = _prediction(pred, grid)
    if ref_preds is None and df is not None and folds is not None:
        ref_preds = build_reference_predictions(df, folds)
    cohort = {name: _prediction(values, grid) for name, values in (ref_preds or {}).items()}
    cohort["Seed"] = pred if seed_pred is None else _prediction(seed_pred, grid)

    block_labels = grid["block"].to_numpy()
    window_labels = grid["window"].to_numpy()
    block_scores = {block: _ranked_scores(pred, grid, block_labels == block, cohort) for block in BLOCKS}
    window_scores = {window: _ranked_scores(pred, grid, window_labels == window, cohort)
                     for window in ("pre208", "val52")}
    window_scores["all"] = _ranked_scores(pred, grid, np.ones(len(grid), dtype=bool), cohort)

    fold_scores = {}
    for name, is_blocks, oos_block in FOLDS:
        is_mask = _matured_mask(grid, is_blocks, block_labels == oos_block)
        in_sample = _ranked_scores(pred, grid, is_mask, cohort)
        fold_scores[name] = _fold_stats(in_sample, block_scores[oos_block])

    aggregate = _fold_means(fold_scores, ("oos_l6", "oos_mean_rank", "l6_degradation", "rank_degradation"))
    pre208, val52 = window_scores["pre208"], window_scores["val52"]
    window_rank_gap = abs(pre208["mean_rank"] - val52["mean_rank"])
    worst_block_l6 = max(scores["l6"] for scores in block_scores.values())
    worst_block_excess = max(0.0, worst_block_l6 - 1.0)

    n_ref = max(1, len(cohort))
    transfer_score = (
        0.45 * aggregate["oos_l6"]
        + 0.30 * val52["l6"]
        + 0.25 * pre208["l6"]
        + 0.08 * ((aggregate["oos_mean_rank"] - 1.0) / n_ref)
        + 0.35 * aggregate["l6_degradation"]
        + 0.06 * aggregate["rank_degradation"]
        + 0.06 * (window_rank_gap / n_ref)
        + 0.20 * worst_block_excess
        + float(complexity_excess)
    )

    leader = window_labels == "val52"
    leader_scores = score_6metrics(pred[leader], grid["actual"].to_numpy()[leader],
                                  grid["volatile_leader_val52"].to_numpy()[leader])
    return {
        "transfer_score": transfer_score, **aggregate,
        "val52_l6": val52["l6"], "pre208_l6": pre208["l6"], "window_rank_gap": window_rank_gap,
        "worst_block_l6": worst_block_l6, "worst_block_excess": worst_block_excess,
        "blocks": {name: _json_scores(scores) for name, scores in block_scores.items()},
        "windows": {name: _json_scores(scores) for name, scores in window_scores.items()},
        "folds": fold_scores,
        "leader_val52_scores": _json_scores({key: leader_scores[key] for key in MEASURES}),
    }


def _origin_loss(pred: np.ndarray, grid: pd.DataFrame, seed_pred: np.ndarray,
                 row_mask: np.ndarray) -> pd.Series:
    actual = grid["actual"].to_numpy()
    error = _prediction(pred, grid) - actual
    seed_error = _prediction(seed_pred, grid) - actual
    errors = pd.DataFrame({"ae": np.abs(error), "se": np.square(error),
                           "seed_ae": np.abs(seed_error), "seed_se": np.square(seed_error),
                           "block": grid["block"]}, index=grid.index)
    seed_scales = errors.groupby("block")[["seed_ae", "seed_se"]].mean().rename(
        columns={"seed_ae": "seed_mae", "seed_se": "seed_mse"})
    per_origin = errors.loc[row_mask].groupby(["origin_date", "block"])[["ae", "se"]].mean()
    per_origin = per_origin.join(seed_scales, on="block")
    scaled_mae = per_origin["ae"] / per_origin["seed_mae"].clip(lower=_SCALE_FLOOR)
    scaled_rmse = np.sqrt(per_origin["se"]) / np.sqrt(per_origin["seed_mse"]).clip(lower=_SCALE_FLOOR)
    loss = (scaled_mae + scaled_rmse) / 2.0
    return loss.droplevel("block").sort_index().rename("loss")


def per_origin_composite_loss(pred: np.ndarray, grid: pd.DataFrame, seed_pred: np.ndarray) -> pd.Series:
    """Average each origin's MAE and RMSE, each scaled by the block's pooled seed metric."""
    return _origin_loss(pred, grid, seed_pred, np.ones(len(grid), dtype=bool))


def jackknife_gain_survives(cand_pred: np.ndarray, champ_pred: np.ndarray, grid: pd.DataFrame,
                            seed_pred: np.ndarray, *, drop_k: int = 2,
                            mask: np.ndarray | None = None) -> tuple[bool, float, list[str]]:
    """Drop the most candidate-favorable origins and test the remaining mean paired gain.

    A mask can select grid rows or chronological origins. Seed scales always use full blocks.
    Tied differences are dropped in date order.
    """
    if drop_k < 0:
        raise ValueError("drop_k must be nonnegative.")
    row_mask = np.ones(len(grid), dtype=bool) if mask is None else np.asarray(mask, dtype=bool)
    if row_mask.shape != (len(grid),):
        dates = grid.index.get_level_values("origin_date")
        unique_dates = dates.unique().sort_values()
        if row_mask.shape != (len(unique_dates),):
            raise ValueError("mask must align to grid rows or chronological origins.")
        row_mask = dates.isin(unique_dates[row_mask])

    diff = _origin_loss(cand_pred, grid, seed_pred, row_mask) - _origin_loss(champ_pred, grid, seed_pred, row_mask)
    dropped = diff.nsmallest(drop_k, keep="first").index
    remaining_mean = float(diff.drop(dropped).mean())
    return remaining_mean < 0.0, remaining_mean, [str(date) for date in dropped]


def simulate_nested_hpo_transfer(
    trial_preds: dict[int, np.ndarray],
    grid: pd.DataFrame,
    *,
    seed_pred: np.ndarray,
    ref_preds: dict[str, np.ndarray],
    default_trial: int = 0,
) -> dict[str, Any]:
    """Select each fold's trial on its in-sample blocks, then score it on its held-out block.

    Selection minimizes in-sample L6 plus 0.20 times the worst in-sample block's L6 excess
    over seed and 0.25 times the summed relative excess beyond the default's 2% guardrails.
    Ties prefer the default, then the lowest trial ID.
    """
    trials = {trial: _prediction(pred, grid) for trial, pred in trial_preds.items()}
    default = trials[default_trial]
    seed_pred = _prediction(seed_pred, grid)
    cohort = {name: _prediction(pred, grid) for name, pred in ref_preds.items()}
    cohort["Seed"] = seed_pred
    block_labels = grid["block"].to_numpy()
    block_masks = {block: block_labels == block for block in BLOCKS}

    fold_scores = {}
    for name, is_blocks, oos_block in FOLDS:
        oos_mask = block_masks[oos_block]
        is_mask = _matured_mask(grid, is_blocks, oos_mask)
        is_block_masks = {b: block_masks[b] & is_mask for b in is_blocks}
        default_is = _slice_scores(default, grid, is_mask)
        seed_is = _slice_scores(seed_pred, grid, is_mask)
        seed_blocks = {b: _slice_scores(seed_pred, grid, mask) for b, mask in is_block_masks.items()}

        def objective(trial: int) -> tuple[float, bool, int]:
            pred = trials[trial]
            scores = _slice_scores(pred, grid, is_mask)
            block_l6 = [scale_normalized_l6(_slice_scores(pred, grid, mask), seed_blocks[b])
                        for b, mask in is_block_masks.items()]
            worst_excess = max(0.0, max(block_l6) - 1.0)
            penalty = sum(relative_excess(scores[k], default_is[k], WINDOW_GUARDRAIL_TOL * default_is[k])
                          for k in _IS_GUARDRAILS if math.isfinite(scores[k]) and math.isfinite(default_is[k]))
            score = scale_normalized_l6(scores, seed_is) + 0.20 * worst_excess + SOFT_PENALTY_WEIGHT * penalty
            return score, trial != default_trial, trial

        chosen = min(trials, key=objective)
        in_sample = _ranked_scores(trials[chosen], grid, is_mask, cohort)
        oos = _ranked_scores(trials[chosen], grid, oos_mask, cohort)
        default_oos_l6 = scale_normalized_l6(_slice_scores(default, grid, oos_mask),
                                             _slice_scores(seed_pred, grid, oos_mask))
        fold_scores[name] = {"chosen_trial": int(chosen), **_fold_stats(in_sample, oos),
                             "default_oos_l6": default_oos_l6, "oos_gain_vs_default": default_oos_l6 - oos["l6"]}

    means = _fold_means(fold_scores, ("oos_l6", "default_oos_l6", "oos_gain_vs_default", "oos_mean_rank",
                                     "rank_degradation", "l6_degradation"))
    return {"folds": fold_scores, "mean_oos_l6": means["oos_l6"],
            "mean_default_oos_l6": means["default_oos_l6"], "mean_oos_gain_vs_default": means["oos_gain_vs_default"],
            "mean_oos_rank": means["oos_mean_rank"], "mean_rank_degradation": means["rank_degradation"],
            "mean_l6_degradation": means["l6_degradation"]}
