# 0f195409 arm 카탈로그

`armed_solution.py`에서 `HARF_ABL_OFF=arm1,arm2`로 끈다. 전부 켬 = 원본(`source_solution.py`)과 예측 바이트 동일
(CPU에서 220개 origin 입력 프레임 동일, GPU에서 eval submission sha 57581edb… 동일 확인).

| 그룹 | arm | 켬(원본) | 끔 |
|---|---|---|---|
| F 피처 | `feat_ret` | 각 블록의 `ret__` 열 | 열 제거 |
| | `feat_z` | `z__` (26주 robust z) | 열 제거 |
| | `feat_slope` | `slope__` (4주 기울기) | 열 제거 (held 값의 slope 롤링도 사라짐) |
| | `feat_vol` | `vol__` (8주 변동성) | 열 제거 (국면 판정용 `vol__OilComplex_LogMean`은 보조 프레임에 유지) |
| | `base_epu` | USEPUINDXD 블록 | 제거 |
| | `base_vix` | Idx_SnPVIX 블록 | 제거 |
| | `base_gpr` | GPRD_THREAT/GPRD/GPRD_ACT 블록 | 제거 |
| | `base_products` | Petronet 제품 4개 블록 | 제거 |
| | `base_n10d` | N10D 블록 | 제거 |
| | `oil_complex` | OilComplex_LogMean/ReturnLevel 블록 | 제거 |
| | `oil_rel` | 유종별 상대 로그가격·상대 수익률 블록 | 제거 |
| | `oil_spread` | 유종 쌍 로그 스프레드 6개 블록 | 제거 |
| | `reversal` | 유종·complex의 ret4/ret8/accel/drawdown 피처 | 제거 (국면 판정용 열은 보조 프레임에 유지) |
| | `dubai_oman_surge` | Dubai·Oman 상대 reversal 피처 | 제거 |
| D 도메인 | `dom_crack` | 크랙 3쌍 | 제거 |
| | `dom_mmnet` | 투기 순포지션 2쌍 | 제거 |
| | `dom_ovx` | OVX 1쌍 | 제거 |
| | `dom_balance` | 재고·가동률·BCOM·LMEX·MOVE 8쌍 | 제거 |
| | `dom_calmspread` | 유종 스프레드 3쌍 | 제거 |
| | `dom_all` | 도메인 공변량 전체 | Chronos 입력·도메인 매칭에서 모두 제거 |
| | `dom_shock_trim` | shock 때 crack/mmnet/ovx만 남김 | shock 때도 전 열 유지(나머지는 비shock 방식) |
| | `dom_shock_proj` | shock 때 crack/mmnet/ovx 수준을 유사 구간으로 투영 | 투영 안 함(수준 t에 고정) |
| | `dom_chg_roll` | 미래 chg4를 고정 수준 기준으로 롤링 | chg4도 t 값에 고정 |
| Q 국면 | `onset_gulf` | onset = OVX 트리거 ∨ 걸프 스프레드 급등 | OVX 트리거만 (regional_led 없음) |
| | `onset_post_peak` | 고점 후 하락 중이면 onset 제외 | 필터 없음 |
| | `shock_cooldown` | onset 후 4주 shock 유지 | onset 당일만 shock |
| | `stress_mix` | stress = 0.4 vol + 0.3 move + 0.3 amplitude 백분위 | vol 백분위만 |
| | `shock_forces_active` | shock이면 calmness 강제 0 | 강제 안 함 |
| | `calm_regime` | calmness 램프(평시 전용 규칙 전체) | calmness 항상 0 |
| R 검색 | `mi_shape` | 유종별 MI 가중 유사도 4회 평균 | 균일 가중 1회 |
| | `point_decay` | 과거 행 0.96 감쇠 | 감쇠 없음 |
| | `query_future_tail` | 과거 16주 + 미래 4주 꼬리 비교 | 과거 16주만 |
| | `observed_only` | 고변동 cooldown은 과거만 비교 | 항상 꼬리 포함 |
| | `short_shape` | 최근 6주 유사도 20% 혼합 | 없음 |
| | `path_rerank_cooldown` | cooldown 때 가격 경로로 재순위 | 없음 |
| | `path_rerank_regional` | 걸프발 onset 때 가격 경로로 재순위 | 없음 |
| | `paths_gulf_col` | 경로에 걸프 스프레드 열 포함 | 제외 |
| | `crude_weights` | 유종 가중 1.5/1.5/1/1 | 균일 |
| | `jump_amp` | p_amp = max(변동성, 2주 점프 백분위) | 변동성만 |
| | `pool` | 유사도 상위 32개 풀 | 자르기 없음 |
| | `vol_excess_pen` | 변동성 과다 벌점 | 없음 |
| | `price_gap_pen` | 가격 수준 차 벌점 | 없음 |
| | `price_gap_calm_form` | 평시는 유사 구간 끝값 기준 | 항상 가격 수준 기준 |
| | `domain_match_pen` | 도메인 차 벌점 | 없음 |
| | `vol_match_blend` | 변동성 크기 유사도 순위 혼합 | 없음 |
| | `separation` | 평시 유사 구간끼리 4주 이상 간격 | 간격 조건 없음 |
| | `calm_dyn_k` | 평시 1·2등 점수차 > 0.01이면 1개 | 항상 최대 개수 |
| | `calm_k` | 평시 최대 2개 | 평시도 ACTIVE_K(3) |
| | `calm_history` | 평시 현재 구간 48주 | 32주 |
| | `shock_query16` | shock 때 현재 구간 16주 | 평시·긴장 기준 길이 |
| | `softmax_w` | 점수 softmax 가중 | 균일 가중 |
| P 투영 | `amp_ratio` | 변동성 비율(0.25~1.0)로 변화량 스케일 | 1 |
| | `onset_amp_cap` | onset 당일 상한 1.5 | 1.0 |
| | `delta_clip` | 변화량 ±6 클립 | 없음 |
| | `consensus` | 유사 구간 불일치 시 축소 | 단순 가중 평균 |
| | `gate_stress` | onset 외에는 stress로 gate 램프 | gate 항상 1 |
| | `held_anchor` | 비유가 BASE 수준 고정값(held) 기준 | scaled[t] 고정 |
| | `projection` | 공변량 투영 | 투영 없이 held만 |
| C 입력 | `step_feats` | future_step_frac·terminal_step 열 | 제거 |
| | `covariate_select` | MI 상위 24개 공변량 | 미래 피처 전부 |

포함 관계: `dom_all` ⊃ `dom_*` 5개 family, `calm_regime` ⊃ 평시 전용 규칙(calm_k, calm_history, calm_dyn_k,
price_gap_calm_form 등), `projection` ⊃ 공변량 쪽 gate·anchor 혼합. greedy는 포함 관계를 따로 처리하지 않고,
상위 arm 제거 후 하위 arm이 효과 없음(예측 동일)이면 그대로 통과·제거된다.
