# HARF 누적 프루닝 실측

| 모델 | Full MAE | Full RMSE | Vol MAE | Vol RMSE | Calm MAE | Δ Full MAE | 가드레일 통과 | 실행 시간(초) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Stage 0 | 3.645715 | 7.018663 | 17.939324 | 27.391390 | 2.954449 | +0.000000 | True | — |
| A | 3.642751 | 7.020166 | 17.992021 | 27.402376 | 2.948792 | -0.002965 | True | 51.395 |
| B | 3.629444 | 6.968581 | 17.715081 | 27.145502 | 2.948236 | -0.016271 | True | 50.362 |
| C | 3.692816 | 6.890919 | 17.210539 | 26.405732 | 3.039073 | +0.047101 | True | 48.755 |

Stage 0은 부모 제출 CSV를 공식 검증기로 다시 채점했다. A·B·C는 오프라인, 스레드 2개 설정으로 병렬 실행했으며 시간은 프로세스 시작부터 종료까지다.

A는 overlap 및 continuation 페널티, softmax 가중치, hard separation을 제거하고 hard cooldown을 축소했다. B는 A에서 mRMR, OVX fade, 0.70 미래 변화량 스케일을 추가로 제거했다. C는 B에서 SNR shrinkage와 regional spread 6열을 추가로 제거했다.

**Bundle B 채택.** A와 B가 Stage 0의 Full MAE 이하이며 C는 허용 상한 3.646을 초과했다.

| 복잡도 | 원본 solution.py | 최종 코드 | 감소량 |
| --- | --- | --- | --- |
| code_lines | 1448 | 793 | 655 |
| ast_statements | 805 | 495 | 310 |
| num_functions | 39 | 31 | 8 |
| num_branches | 65 | 30 | 35 |
| num_env_switches | 10 | 1 | 9 |

최종 단독 실행 33.507초. 공식 아키텍처·제출·가드레일 검증 통과. 최종 지표는 위 B행과 같으며, 2,688개 예측의 max_abs_diff = 0.0. 유일한 환경변수는 제출 경로 HARF_OUT_SUBMISSION이다.
