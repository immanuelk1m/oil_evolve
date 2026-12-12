"""results/*.{json,csv} -> REPORT.md"""
import json
import re
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
R = HERE / "results"
rep, base = json.loads((R / "report.json").read_text()), json.loads((R / "baseline.json").read_text())
loo, g = pd.read_csv(R / "loo.csv").set_index("arm"), pd.read_csv(R / "greedy.csv")
removed = json.loads((R / "greedy_accepted.json").read_text())["removed"]
what = {m[1]: m[2].strip() for m in re.finditer(r"\| `(\w+)` \| (.+?) \|", (HERE / "arms.md").read_text())}
O, S = rep["original"], rep["simplified"]
NAMES = {"full_mae": "Full MAE", "full_rmse": "Full RMSE", "calm_mae": "Calm MAE", "vol_mae": "Vol MAE",
         "vol_rmse": "Vol RMSE"}
EXTRA = {**{f"mae_h{h}": f"h{h} MAE" for h in range(1, 5)}, "mae_Com_DubaiOil": "Dubai MAE",
         "mae_Com_OmanOil": "Oman MAE", "mae_Com_BrentCrudeOil": "Brent MAE", "mae_Com_CrudeOil": "WTI MAE"}


def table(p, keys, gated):
    out = ["| 지표 | 원본 | 단순화 | 변화 |" + (" 허용 상한 | 판정 |" if gated else ""),
           "|---|---:|---:|---:|" + ("---:|---|" if gated else "")]
    for k, n in keys.items():
        o, s = O[p][k], S[p][k]
        row = f"| {n} | {o:.4f} | {s:.4f} | {s - o:+.4f} ({100 * (s / o - 1):+.2f}%) |"
        if gated:
            lim = o if k == "full_mae" else o * 1.01
            row += f" {lim:.4f} | {'통과' if s <= lim else '실패'} |"
        out.append(row)
    return out


c0, c1 = O["complexity"], S["complexity"]
L = ["# 0f195409 ablation · 단순화 결과", "", "단순화 모델 id: **`0f195409_prone`** (이볼빙 seed: `harf_task/seed_harf_0f195409_prone.py`)", "",
     f"**60개 arm 중 {len(removed)}개를 제거했고, 두 기간 모두 성능 조건을 통과했다.** "
     f"Full MAE는 val52 {O['val52']['full_mae']:.4f} → {S['val52']['full_mae']:.4f}, "
     f"eval168 {O['eval']['full_mae']:.4f} → {S['eval']['full_mae']:.4f}. "
     f"코드는 {c0['code_lines']} → {c1['code_lines']}줄.", "",
     "판정 조건(두 기간 모두): Full MAE ≤ 원본, 나머지 네 지표 ≤ 원본 × 1.01, eval은 공식 가드레일 통과.", "",
     "## 성능", "", "### eval168", "", *table("eval", NAMES, True), "", "### val52", "", *table("val52", NAMES, True), "",
     "### 판정에 쓰지 않은 세부 지표 (eval168)", "", *table("eval", EXTRA, False), "",
     "### 판정에 쓰지 않은 세부 지표 (val52)", "", *table("val52", EXTRA, False), "",
     f"공식 검증기: feasible={S['feasible']}, 아키텍처 규정 위반 {len(S['compliance'][1])}건.", "",
     "## 복잡도 (공식 검증기 기준)", "", "| 항목 | 원본 | 단순화 | 변화 |", "|---|---:|---:|---:|"]
for k, n in (("code_lines", "코드 줄"), ("ast_statements", "AST 문장"), ("num_branches", "분기"),
             ("num_functions", "함수"), ("num_env_switches", "환경변수 스위치")):
    L.append(f"| {n} | {c0[k]} | {c1[k]} | {c1[k] - c0[k]:+d} |")
L += ["", "## 해석할 때 주의할 점", "",
      "- **eval 개선폭은 우연과 구분되지 않는다.** origin 블록 부트스트랩 95% 구간이 −0.067 ~ +0.044로 0을 포함하고, "
      "168개 origin 중 82개가 좋아지고 86개가 나빠졌다. val52도 −0.153 ~ +0.023으로 0을 포함한다. "
      "\"더 좋아졌다\"가 아니라 \"단순화해도 나빠지지 않았다\"로 읽어야 한다.",
      "- **평균 안에서 주고받은 것이 있다.** eval에서 급변 구간(Vol MAE)은 3.9% 좋아졌고, 평시(Calm MAE)는 0.8% "
      "나빠져 1% 허용치에 가깝다. WTI MAE는 1.8% 나빠졌다(판정 지표 아님).",
      "- **3.5082는 공정 수치가 아니다.** 제거할 arm을 eval 점수까지 보고 골랐다. 공정 튜닝 수치(원본 3.7296, "
      "ce95e3ef 3.8545)와 직접 비교하면 안 된다. 원본의 3.7296도 Vol RMSE 28.611로 가드레일 상한 28.361을 넘는다.",
      "- **제거 순서에 따라 결과가 달라질 수 있다.** 한 번에 하나씩 빼는 방식이라 다른 조합은 시험하지 않았다.", "",
      f"## 제거한 arm {len(removed)}개 (제거 순서)", "",
      "| # | arm | 원본에서 하던 일 | 단독 제거 Δ val52 | 단독 제거 Δ eval | 누적 val52 | 누적 eval |",
      "|---:|---|---|---:|---:|---:|---:|"]
for i, r in enumerate(g[g.decision == "removed"].itertuples(), 1):
    L.append(f"| {i} | `{r.arm}` | {what[r.arm]} | {loo.val52_d_full_mae[r.arm]:+.4f} | {loo.eval_d_full_mae[r.arm]:+.4f}"
             f" | {r.val52_full_mae:.4f} | {r.eval_full_mae:.4f} |")
kept = [a for a in loo.index if a not in removed]
last = g[g.decision == "kept"].groupby("arm").last()
SHORT = {"full_mae": "Full MAE", "full_rmse": "Full RMSE", "calm_mae": "Calm MAE", "vol_mae": "Vol MAE", "vol_rmse": "Vol RMSE"}
L += ["", f"## 유지한 arm {len(kept)}개", "",
      "탈락 이유는 2차(10개 제거 상태에서 추가로 뺐을 때) 기준. val52에서 탈락하면 eval은 돌리지 않았다.", "",
      "| arm | 하는 일 | 단독 제거 Δ val52 | 단독 제거 Δ eval | 탈락 이유 (값 > 상한) |", "|---|---|---:|---:|---|"]
for a in sorted(kept, key=lambda a: -loo.eval_d_full_mae[a]):
    why = last.why[a]
    for k, n in SHORT.items():
        why = re.sub(rf"\b{k}\b", n, why)
    L.append(f"| `{a}` | {what[a]} | {loo.val52_d_full_mae[a]:+.4f} | {loo.eval_d_full_mae[a]:+.4f} | {why} |")
L += ["", "## 검증", "",
      "- armed 전부 켬 == 원본: CPU 입력 220개 origin 동일, GPU 예측 두 기간 바이트 동일.",
      "- 단순화본 == armed에서 10개 끔: CPU 입력 220개 origin float32 동일, GPU 예측 두 기간 바이트 동일.",
      "- 실패한 실행 0건.", "",
      "## 파일", "", "- `simplified_solution.py`: 최종 모델", "- `make_simplified.py`: 원본에서 최종 모델을 만드는 편집 목록",
      "- `armed_solution.py`, `arms.md`: arm 스위치 버전과 카탈로그", "- `results/loo.csv`, `results/greedy.csv`: 전체 측정값",
      "- 재실행: `.venv/bin/python 0f195409_abulation/ablate.py <setup|verify|loo|greedy|final|report>` 후 `make_report.py`", ""]
(HERE / "REPORT.md").write_text("\n".join(L))
