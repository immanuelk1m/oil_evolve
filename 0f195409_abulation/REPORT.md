# 0f195409 ablation · 단순화 결과

단순화 모델 id: **`0f195409_prone`** (이볼빙 seed: `harf_task/seed_harf_0f195409_prone.py`)

**60개 arm 중 10개를 제거했고, 두 기간 모두 성능 조건을 통과했다.** Full MAE는 val52 6.1862 → 6.1124, eval168 3.5163 → 3.5082. 코드는 516 → 443줄.

판정 조건(두 기간 모두): Full MAE ≤ 원본, 나머지 네 지표 ≤ 원본 × 1.01, eval은 공식 가드레일 통과.

## 성능

### eval168

| 지표 | 원본 | 단순화 | 변화 | 허용 상한 | 판정 |
|---|---:|---:|---:|---:|---|
| Full MAE | 3.5163 | 3.5082 | -0.0080 (-0.23%) | 3.5163 | 통과 |
| Full RMSE | 6.7493 | 6.6437 | -0.1056 (-1.56%) | 6.8168 | 통과 |
| Calm MAE | 2.8694 | 2.8924 | +0.0230 (+0.80%) | 2.8981 | 통과 |
| Vol MAE | 16.8923 | 16.2419 | -0.6504 (-3.85%) | 17.0612 | 통과 |
| Vol RMSE | 26.2797 | 25.6076 | -0.6721 (-2.56%) | 26.5425 | 통과 |

### val52

| 지표 | 원본 | 단순화 | 변화 | 허용 상한 | 판정 |
|---|---:|---:|---:|---:|---|
| Full MAE | 6.1862 | 6.1124 | -0.0738 (-1.19%) | 6.1862 | 통과 |
| Full RMSE | 7.9062 | 7.8455 | -0.0607 (-0.77%) | 7.9853 | 통과 |
| Calm MAE | 5.3864 | 5.3260 | -0.0604 (-1.12%) | 5.4403 | 통과 |
| Vol MAE | 11.5476 | 11.3843 | -0.1633 (-1.41%) | 11.6631 | 통과 |
| Vol RMSE | 13.4766 | 13.3831 | -0.0935 (-0.69%) | 13.6114 | 통과 |

### 판정에 쓰지 않은 세부 지표 (eval168)

| 지표 | 원본 | 단순화 | 변화 |
|---|---:|---:|---:|
| h1 MAE | 2.1740 | 2.1690 | -0.0050 (-0.23%) |
| h2 MAE | 3.3440 | 3.3471 | +0.0031 (+0.09%) |
| h3 MAE | 4.0320 | 4.0487 | +0.0167 (+0.42%) |
| h4 MAE | 4.5151 | 4.4681 | -0.0471 (-1.04%) |
| Dubai MAE | 3.9080 | 3.8583 | -0.0496 (-1.27%) |
| Oman MAE | 3.9045 | 3.8536 | -0.0509 (-1.30%) |
| Brent MAE | 3.1222 | 3.1356 | +0.0133 (+0.43%) |
| WTI MAE | 3.1303 | 3.1854 | +0.0551 (+1.76%) |

### 판정에 쓰지 않은 세부 지표 (val52)

| 지표 | 원본 | 단순화 | 변화 |
|---|---:|---:|---:|
| h1 MAE | 4.3475 | 4.2845 | -0.0631 (-1.45%) |
| h2 MAE | 5.6254 | 5.5138 | -0.1117 (-1.98%) |
| h3 MAE | 6.7050 | 6.6191 | -0.0859 (-1.28%) |
| h4 MAE | 8.0669 | 8.0324 | -0.0344 (-0.43%) |
| Dubai MAE | 6.0400 | 5.9827 | -0.0573 (-0.95%) |
| Oman MAE | 6.0125 | 5.9564 | -0.0561 (-0.93%) |
| Brent MAE | 6.3554 | 6.2709 | -0.0845 (-1.33%) |
| WTI MAE | 6.3368 | 6.2397 | -0.0971 (-1.53%) |

공식 검증기: feasible=True, 아키텍처 규정 위반 0건.

## 복잡도 (공식 검증기 기준)

| 항목 | 원본 | 단순화 | 변화 |
|---|---:|---:|---:|
| 코드 줄 | 516 | 443 | -73 |
| AST 문장 | 352 | 300 | -52 |
| 분기 | 23 | 19 | -4 |
| 함수 | 18 | 17 | -1 |
| 환경변수 스위치 | 0 | 0 | +0 |

## 해석할 때 주의할 점

- **eval 개선폭은 우연과 구분되지 않는다.** origin 블록 부트스트랩 95% 구간이 −0.067 ~ +0.044로 0을 포함하고, 168개 origin 중 82개가 좋아지고 86개가 나빠졌다. val52도 −0.153 ~ +0.023으로 0을 포함한다. "더 좋아졌다"가 아니라 "단순화해도 나빠지지 않았다"로 읽어야 한다.
- **평균 안에서 주고받은 것이 있다.** eval에서 급변 구간(Vol MAE)은 3.9% 좋아졌고, 평시(Calm MAE)는 0.8% 나빠져 1% 허용치에 가깝다. WTI MAE는 1.8% 나빠졌다(판정 지표 아님).
- **3.5082는 공정 수치가 아니다.** 제거할 arm을 eval 점수까지 보고 골랐다. 공정 튜닝 수치(원본 3.7296, ce95e3ef 3.8545)와 직접 비교하면 안 된다. 원본의 3.7296도 Vol RMSE 28.611로 가드레일 상한 28.361을 넘는다.
- **제거 순서에 따라 결과가 달라질 수 있다.** 한 번에 하나씩 빼는 방식이라 다른 조합은 시험하지 않았다.

## 제거한 arm 10개 (제거 순서)

| # | arm | 원본에서 하던 일 | 단독 제거 Δ val52 | 단독 제거 Δ eval | 누적 val52 | 누적 eval |
|---:|---|---|---:|---:|---:|---:|
| 1 | `consensus` | 유사 구간 불일치 시 축소 | -0.0227 | -0.0183 | 6.1635 | 3.4979 |
| 2 | `calm_k` | 평시 최대 2개 | -0.0522 | +0.0001 | 6.1113 | 3.4981 |
| 3 | `held_anchor` | 비유가 BASE 수준 고정값(held) 기준 | -0.0111 | +0.0045 | 6.1004 | 3.5019 |
| 4 | `delta_clip` | 변화량 ±6 클립 | +0.0000 | -0.0000 | 6.1004 | 3.5025 |
| 5 | `softmax_w` | 점수 softmax 가중 | -0.0001 | +0.0001 | 6.1005 | 3.5028 |
| 6 | `paths_gulf_col` | 경로에 걸프 스프레드 열 포함 | +0.0000 | +0.0015 | 6.1005 | 3.5045 |
| 7 | `dom_shock_proj` | shock 때 crack/mmnet/ovx 수준을 유사 구간으로 투영 | -0.0046 | +0.0059 | 6.0806 | 3.5162 |
| 8 | `price_gap_calm_form` | 평시는 유사 구간 끝값 기준 | +0.0056 | +0.0005 | 6.0986 | 3.5100 |
| 9 | `crude_weights` | 유종 가중 1.5/1.5/1/1 | +0.0000 | +0.0137 | 6.0777 | 3.5068 |
| 10 | `dom_ovx` | OVX 1쌍 | +0.0402 | -0.0043 | 6.1124 | 3.5082 |

## 유지한 arm 50개

탈락 이유는 2차(10개 제거 상태에서 추가로 뺐을 때) 기준. val52에서 탈락하면 eval은 돌리지 않았다.

| arm | 하는 일 | 단독 제거 Δ val52 | 단독 제거 Δ eval | 탈락 이유 (값 > 상한) |
|---|---|---:|---:|---|
| `onset_post_peak` | 고점 후 하락 중이면 onset 제외 | +0.0063 | +0.4280 | eval Full MAE 4.088694 > 3.516260; eval Full RMSE 7.3186 > 6.8168; eval Calm MAE 3.5062 > 2.8981 |
| `gate_stress` | onset 외에는 stress로 gate 램프 | +0.2188 | +0.4168 | val52 Full MAE 6.263047 > 6.186195; val52 Full RMSE 8.1790 > 7.9853; val52 Calm MAE 5.5893 > 5.4403 |
| `dom_all` | 도메인 공변량 전체 | +0.0259 | +0.4094 | eval Full MAE 3.954637 > 3.516260; eval Full RMSE 7.1709 > 6.8168; eval Calm MAE 3.2880 > 2.8981; eval Vol MAE 17.7393 > 17.0612; eval Vol RMSE 27.0250 > 26.5425 |
| `covariate_select` | MI 상위 24개 공변량 | +0.2612 | +0.2555 | val52 Full RMSE 8.2589 > 7.9853; val52 Vol MAE 11.6719 > 11.6631; val52 Vol RMSE 14.2356 > 13.6114 |
| `query_future_tail` | 과거 16주 + 미래 4주 꼬리 비교 | +0.0145 | +0.2280 | val52 Full RMSE 7.9965 > 7.9853 |
| `feat_vol` | `vol__` (8주 변동성) | +0.0051 | +0.1711 | val52 Full MAE 6.226861 > 6.186195; val52 Full RMSE 8.0186 > 7.9853; val52 Vol MAE 11.9057 > 11.6631; val52 Vol RMSE 13.9745 > 13.6114 |
| `reversal` | 유종·complex의 ret4/ret8/accel/drawdown 피처 | +0.1451 | +0.1298 | val52 Full RMSE 8.0894 > 7.9853; val52 Vol RMSE 13.6561 > 13.6114 |
| `base_products` | Petronet 제품 4개 블록 | +0.0128 | +0.1288 | val52 Full MAE 6.245449 > 6.186195; val52 Vol MAE 11.6729 > 11.6631; val52 Vol RMSE 13.6675 > 13.6114 |
| `dom_balance` | 재고·가동률·BCOM·LMEX·MOVE 8쌍 | +0.0115 | +0.1154 | eval Full MAE 3.637682 > 3.516260; eval Calm MAE 3.0253 > 2.8981 |
| `base_gpr` | GPRD_THREAT/GPRD/GPRD_ACT 블록 | -0.0948 | +0.1097 | eval Full MAE 3.641852 > 3.516260; eval Full RMSE 6.9733 > 6.8168; eval Calm MAE 2.9332 > 2.8981; eval Vol MAE 18.2956 > 17.0612; eval Vol RMSE 27.3392 > 26.5425 |
| `mi_shape` | 유종별 MI 가중 유사도 4회 평균 | -0.0908 | +0.0989 | eval Full MAE 3.590884 > 3.516260; eval Calm MAE 2.9618 > 2.8981 |
| `feat_slope` | `slope__` (4주 기울기) | +0.0098 | +0.0910 | val52 Full MAE 6.199708 > 6.186195; val52 Full RMSE 8.0590 > 7.9853; val52 Vol RMSE 13.7648 > 13.6114 |
| `feat_ret` | 각 블록의 `ret__` 열 | +0.0888 | +0.0904 | val52 Full MAE 6.270827 > 6.186195; val52 Full RMSE 8.0408 > 7.9853; val52 Calm MAE 5.5311 > 5.4403 |
| `dom_shock_trim` | shock 때 crack/mmnet/ovx만 남김 | -0.0453 | +0.0880 | eval Full MAE 3.593716 > 3.516260; eval Full RMSE 7.0510 > 6.8168; eval Vol MAE 18.2979 > 17.0612; eval Vol RMSE 28.0011 > 26.5425 |
| `calm_history` | 평시 현재 구간 48주 | -0.0374 | +0.0784 | val52 Vol MAE 11.7333 > 11.6631; val52 Vol RMSE 13.7384 > 13.6114 |
| `calm_regime` | calmness 램프(평시 전용 규칙 전체) | +0.0032 | +0.0738 | val52 Full MAE 6.210677 > 6.186195; val52 Vol MAE 11.7993 > 11.6631; val52 Vol RMSE 13.7103 > 13.6114 |
| `shock_cooldown` | onset 후 4주 shock 유지 | +0.0715 | +0.0732 | val52 Full MAE 6.292624 > 6.186195; val52 Full RMSE 8.0599 > 7.9853; val52 Calm MAE 5.5708 > 5.4403 |
| `oil_complex` | OilComplex_LogMean/ReturnLevel 블록 | +0.0233 | +0.0724 | eval Full MAE 3.648171 > 3.516260; eval Full RMSE 7.0389 > 6.8168; eval Calm MAE 2.9288 > 2.8981; eval Vol MAE 18.5220 > 17.0612; eval Vol RMSE 27.5464 > 26.5425 |
| `point_decay` | 과거 행 0.96 감쇠 | -0.1289 | +0.0690 | eval Full MAE 3.625336 > 3.516260; eval Full RMSE 6.8383 > 6.8168; eval Calm MAE 2.9663 > 2.8981; eval Vol MAE 17.2535 > 17.0612 |
| `path_rerank_regional` | 걸프발 onset 때 가격 경로로 재순위 | +0.0000 | +0.0679 | eval Full MAE 3.589592 > 3.516260; eval Full RMSE 7.1083 > 6.8168; eval Vol MAE 17.9867 > 17.0612; eval Vol RMSE 28.2146 > 26.5425 |
| `oil_rel` | 유종별 상대 로그가격·상대 수익률 블록 | -0.0421 | +0.0648 | eval Full MAE 3.604365 > 3.516260; eval Calm MAE 2.9683 > 2.8981 |
| `dom_crack` | 크랙 3쌍 | -0.1002 | +0.0646 | eval Full MAE 3.592972 > 3.516260; eval Full RMSE 6.8526 > 6.8168; eval Calm MAE 2.9343 > 2.8981; eval Vol MAE 17.2131 > 17.0612; eval Vol RMSE 26.6145 > 26.5425 |
| `base_vix` | Idx_SnPVIX 블록 | -0.0053 | +0.0638 | val52 Full RMSE 7.9862 > 7.9853 |
| `pool` | 유사도 상위 32개 풀 | +0.0451 | +0.0637 | val52 Vol MAE 11.8933 > 11.6631; val52 Vol RMSE 13.7731 > 13.6114 |
| `separation` | 평시 유사 구간끼리 4주 이상 간격 | +0.1020 | +0.0580 | val52 Full MAE 6.289603 > 6.186195; val52 Full RMSE 8.0216 > 7.9853; val52 Calm MAE 5.4963 > 5.4403 |
| `dubai_oman_surge` | Dubai·Oman 상대 reversal 피처 | -0.1369 | +0.0560 | eval Full MAE 3.605485 > 3.516260; eval Calm MAE 2.9644 > 2.8981 |
| `oil_spread` | 유종 쌍 로그 스프레드 6개 블록 | +0.0833 | +0.0522 | val52 Full MAE 6.245477 > 6.186195; val52 Full RMSE 8.1337 > 7.9853; val52 Calm MAE 5.4446 > 5.4403; val52 Vol RMSE 13.7977 > 13.6114 |
| `stress_mix` | stress = 0.4 vol + 0.3 move + 0.3 amplitude 백분위 | -0.1061 | +0.0502 | eval Full MAE 3.583518 > 3.516260; eval Calm MAE 2.9748 > 2.8981 |
| `shock_query16` | shock 때 현재 구간 16주 | -0.0293 | +0.0478 | eval Full MAE 3.544251 > 3.516260; eval Full RMSE 6.8967 > 6.8168; eval Vol MAE 17.6847 > 17.0612; eval Vol RMSE 27.2046 > 26.5425 |
| `jump_amp` | p_amp = max(변동성, 2주 점프 백분위) | -0.0095 | +0.0463 | eval Full MAE 3.583515 > 3.516260; eval Calm MAE 2.9672 > 2.8981 |
| `onset_gulf` | onset = OVX 트리거 ∨ 걸프 스프레드 급등 | +0.0000 | +0.0457 | eval Full MAE 3.553182 > 3.516260; eval Calm MAE 2.9159 > 2.8981 |
| `calm_dyn_k` | 평시 1·2등 점수차 > 0.01이면 1개 | -0.1270 | +0.0449 | eval Full MAE 3.548692 > 3.516260; eval Calm MAE 2.9326 > 2.8981 |
| `dom_mmnet` | 투기 순포지션 2쌍 | -0.0567 | +0.0422 | eval Full MAE 3.542688 > 3.516260; eval Calm MAE 2.9081 > 2.8981 |
| `base_epu` | USEPUINDXD 블록 | +0.0300 | +0.0365 | val52 Full MAE 6.187826 > 6.186195 |
| `base_n10d` | N10D 블록 | +0.0551 | +0.0361 | val52 Calm MAE 5.4451 > 5.4403 |
| `path_rerank_cooldown` | cooldown 때 가격 경로로 재순위 | +0.1859 | +0.0329 | val52 Full MAE 6.337143 > 6.186195; val52 Full RMSE 8.1675 > 7.9853; val52 Calm MAE 5.5843 > 5.4403 |
| `dom_calmspread` | 유종 스프레드 3쌍 | -0.0060 | +0.0310 | eval Full MAE 3.562323 > 3.516260; eval Calm MAE 2.9489 > 2.8981 |
| `vol_match_blend` | 변동성 크기 유사도 순위 혼합 | +0.0052 | +0.0288 | eval Full MAE 3.532534 > 3.516260; eval Calm MAE 2.9199 > 2.8981 |
| `vol_excess_pen` | 변동성 과다 벌점 | +0.0225 | +0.0264 | eval Full MAE 3.523347 > 3.516260; eval Calm MAE 2.9058 > 2.8981 |
| `feat_z` | `z__` (26주 robust z) | +0.1044 | +0.0261 | val52 Full MAE 6.226164 > 6.186195; val52 Full RMSE 8.0565 > 7.9853; val52 Vol MAE 11.6666 > 11.6631 |
| `amp_ratio` | 변동성 비율(0.25~1.0)로 변화량 스케일 | -0.0022 | +0.0186 | eval Full MAE 3.530476 > 3.516260 |
| `onset_amp_cap` | onset 당일 상한 1.5 | +0.0034 | +0.0149 | eval Full MAE 3.520308 > 3.516260 |
| `short_shape` | 최근 6주 유사도 20% 혼합 | -0.1430 | +0.0135 | val52 Calm MAE 5.4511 > 5.4403 |
| `shock_forces_active` | shock이면 calmness 강제 0 | -0.0209 | +0.0127 | eval Full MAE 3.520346 > 3.516260; eval Calm MAE 2.9147 > 2.8981 |
| `observed_only` | 고변동 cooldown은 과거만 비교 | -0.0569 | +0.0120 | eval Calm MAE 2.9001 > 2.8981 |
| `price_gap_pen` | 가격 수준 차 벌점 | -0.0569 | +0.0112 | val52 Full MAE 6.192947 > 6.186195 |
| `dom_chg_roll` | 미래 chg4를 고정 수준 기준으로 롤링 | -0.0149 | +0.0107 | eval Full MAE 3.588384 > 3.516260; eval Full RMSE 6.8386 > 6.8168; eval Calm MAE 2.9440 > 2.8981 |
| `projection` | 공변량 투영 | +0.0746 | +0.0100 | val52 Full MAE 6.289190 > 6.186195; val52 Full RMSE 8.0747 > 7.9853; val52 Calm MAE 5.5084 > 5.4403 |
| `step_feats` | future_step_frac·terminal_step 열 | -0.1083 | +0.0032 | eval Full MAE 3.522536 > 3.516260 |
| `domain_match_pen` | 도메인 차 벌점 | +0.0000 | +0.0015 | eval Full MAE 3.528349 > 3.516260; eval Calm MAE 2.9135 > 2.8981 |

## 검증

- armed 전부 켬 == 원본: CPU 입력 220개 origin 동일, GPU 예측 두 기간 바이트 동일.
- 단순화본 == armed에서 10개 끔: CPU 입력 220개 origin float32 동일, GPU 예측 두 기간 바이트 동일.
- 실패한 실행 0건.

## 파일

- `simplified_solution.py`: 최종 모델
- `make_simplified.py`: 원본에서 최종 모델을 만드는 편집 목록
- `armed_solution.py`, `arms.md`: arm 스위치 버전과 카탈로그
- `results/loo.csv`, `results/greedy.csv`: 전체 측정값
- 재실행: `.venv/bin/python 0f195409_abulation/ablate.py <setup|verify|loo|greedy|final|report>` 후 `make_report.py`
