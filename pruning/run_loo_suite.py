"""Run each single-axis HARF ablation and score its saved predictions."""
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ML = HERE.parent
OUT = HERE / "loo_results"
BEST = ML / "runs/20261208_162452_harf_chronos2_resume100_step50/workspace/best_submission/submission.csv"
AXES = """
s1_overlap_off OVERLAP_PENALTY 0
s1_cont_off CONT_PENALTY 0
s1_level_off LEVEL_PENALTY 0
s1_vol_pen_off VOL_PENALTY 0
s1_vol_match_off VOL_MATCH_BLEND 0
s1_hard_sep_off HARD_SEP_ONLY 0
s1_pool_24 POOL_SIZE 24
s2_mrmr_off USE_MRMR 0
s2_drop_balance DROP_FAMILY balance
s2_drop_cross_asset DROP_FAMILY cross_asset
s2_drop_spread DROP_FAMILY spread
s2_drop_crack DROP_FAMILY crack
s2_drop_mm DROP_FAMILY mm
s2_onset_amp_cap_off ONSET_AMP_CAP 1.0
s2_uniform_analog_w UNIFORM_ANALOG_W 1
s2_snr_off USE_SNR 0
s2_amp_ratio_off USE_AMP_RATIO 0
s2_delta_scale_1 FUTURE_DELTA_SCALE 1.0
s2_delta_proj_off FUTURE_DELTA_SCALE 0.0
s3_cooldown_gate_off COOLDOWN_STRESS_GATE 0
s3_onset_mag_off ONSET_MAG_BLEND 0.0
s3_post_onset_amp_off POST_ONSET_AMP_GATE 0
s3_cooldown_hard_off COOLDOWN_HARD off
s3_ovx_fade_off USE_OVX_FADE 0
s3_stress_fade_off USE_STRESS_FADE 0
s3_calm_query_16 CALM_QUERY 16
s3_diverse_query_16 DIVERSE_QUERY 16
s3_calm_k_3 CALM_K_ONLY 3
s3_cooldown_0 ONSET_COOLDOWN 0
""".strip().splitlines()
KEY = ["origin_date", "target", "horizon"]


def truth():
    frame = pd.read_csv(ML.parent / "data/df.csv").sort_values("dt").reset_index(drop=True)
    folds = pd.read_csv(ML.parent / "original_run/fold_table.csv")
    rows = []
    for target in ["Com_DubaiOil", "Com_OmanOil", "Com_BrentCrudeOil", "Com_CrudeOil"]:
        prices = frame[target]
        logs = np.log(prices)
        moves = (logs.shift(-4) - logs).abs()
        threshold = moves[frame.dt < "2023-01-01"].quantile(.9)
        for fold in folds.itertuples():
            assert frame.dt.iloc[fold.origin_idx] == fold.origin_dt
            for h in range(1, 5):
                actual = prices.iloc[getattr(fold, f"future_{h}_idx")]
                rows.append((fold.origin_dt, target, h, actual, moves.iloc[fold.origin_idx] > threshold))
    return pd.DataFrame(rows, columns=KEY + ["actual", "volatile"]).set_index(KEY)


def predictions(path, index):
    data = pd.read_csv(path, converters={"pred_price": float}).set_index(KEY)
    if len(data) != 2688 or not data.index.is_unique:
        raise ValueError(f"Invalid grid in {path}")
    values = data.pred_price.reindex(index).to_numpy()
    if not (np.isfinite(values) & (values > 0)).all():
        raise ValueError(f"Missing or invalid predictions in {path}")
    return values


def scores(pred, grid):
    err = pred - grid.actual.to_numpy()
    vol = grid.volatile.to_numpy()
    return dict(full_mae=np.abs(err).mean(), full_rmse=np.sqrt(np.mean(err**2)),
                vol_mae=np.abs(err[vol]).mean(), vol_rmse=np.sqrt(np.mean(err[vol]**2)),
                calm_mae=np.abs(err[~vol]).mean())


def main():
    OUT.mkdir(exist_ok=True)
    grid = truth()
    best = predictions(BEST, grid.index)
    base = scores(best, grid)
    assert grid.volatile.sum() == 124 and round(base["full_mae"], 6) == 3.645715
    summary = OUT / "summary.csv"
    times = pd.read_csv(summary).set_index("exp").elapsed_s.to_dict() if summary.exists() else {}
    env = {k: v for k, v in os.environ.items() if not k.startswith("LOO_")}
    env.update(HF_HUB_OFFLINE="1")
    for key in "OMP_NUM_THREADS OPENBLAS_NUM_THREADS MKL_NUM_THREADS VECLIB_MAXIMUM_THREADS TORCH_NUM_THREADS".split():
        env[key] = "2"

    def run(axis):
        name, key, value = axis.split()
        path = OUT / f"{name}.csv"
        try:
            pred = predictions(path, grid.index)
            elapsed = times.get(name, np.nan)
        except (FileNotFoundError, ValueError, KeyError):
            started = time.monotonic()
            subprocess.run([ML / ".venv/bin/python", HERE / "stage0_clean.py"], cwd=HERE,
                           env={**env, "LOO_" + key: value, "HARF_OUT_SUBMISSION": str(path)}, check=True)
            pred = predictions(path, grid.index)
            elapsed = time.monotonic() - started
        metrics = scores(pred, grid)
        row = dict(exp=name, stage=int(name[1]))
        for k, v in metrics.items():
            row[k] = v
            if k != "vol_rmse":
                row["d_" + k] = v - base[k]
        row.update(changed_rows=np.count_nonzero(pred != best),
                   guardrails_ok=metrics["full_rmse"] <= 7.418362 and metrics["vol_mae"] <= 18.697266 and metrics["vol_rmse"] <= 28.360822,
                   elapsed_s=elapsed)
        print(name, row["d_full_mae"], flush=True)
        return row

    with ThreadPoolExecutor(max_workers=3) as pool:
        results = pd.DataFrame(pool.map(run, AXES))
    results.to_csv(summary, index=False)
    immediate = results.guardrails_ok & (results.d_full_mae <= 0) & (results.d_full_rmse <= 0) & (results.d_vol_mae <= 0) & (results.vol_rmse <= base["vol_rmse"])
    low = ~immediate & results.guardrails_ok & (results.d_full_mae <= .01)
    lines = ["# HARF 단일 축 LOO", "", "Stage 0 기준 " + ", ".join(f"{k} {v:.6f}" for k, v in base.items()), "",
             "2,688행 중 volatile 124행. Δ는 실험 − Stage 0. changed_rows는 예측값이 다른 행 수.",
             "즉시 후보는 공식 가드레일을 통과하고 Full·Volatile MAE/RMSE가 모두 유지 또는 개선된 단일 변경이다. 저기여 후보는 나머지 중 가드레일 통과 및 Δ Full MAE ≤ 0.01인 경우다. 조합 효과는 미측정이다."]
    for title, mask in [("즉시 프루닝 가능", immediate), ("저기여 프루닝 후보", low), ("핵심 유지", ~(immediate | low))]:
        lines += ["", "## " + title, "", "| 실험 | Δ Full MAE | Δ Vol MAE | 변경 행 |", "|---|---:|---:|---:|"]
        for r in results[mask].sort_values("d_full_mae").itertuples():
            lines.append(f"| {r.exp} | {r.d_full_mae:+.6f} | {r.d_vol_mae:+.6f} | {r.changed_rows} |")
    lines += ["", "## 전체 측정값", "", "| " + " | ".join(results.columns) + " |",
              "|" + "|".join(["---"] * len(results.columns)) + "|"]
    for values in results.itertuples(index=False, name=None):
        cells = [f"{v:.6f}" if isinstance(v, float) else str(v) for v in values]
        lines.append("| " + " | ".join(cells) + " |")
    (OUT / "summary.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
