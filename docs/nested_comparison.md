# Phase 5 비교 실험과 `leader`

`leader`의 기본 화면은 Nested OOS 실험만 읽는다. `p`는 기존 val52 튜닝 결과와 전환하고, `v`(Tab)는 평가 168주와 검증 260주를 전환한다. Nested 검증 순위는 선택된 trial의 5개 블록 전체 지표(`nested.windows.all`)로 계산하며, HPO 목적함수나 3개 OOS 폴드 평균과는 다르다. 앞 208주와 마지막 52주의 MAE는 하단 패널에서 따로 확인한다. 기존 방식의 검증 탭은 52주다. `↑↓`로 모델을 고르면 하단에서 진행 상황, 탐색 범위, 선택 결과를 볼 수 있다. 자동 갱신 외에 `u`로 직접 갱신할 수 있다. 숫자가 없는 모델은 순위에서 제외된다. **모든 모델이 끝날 때까지 순위는 잠정치**다. `leader <CSV>`는 지정한 CSV를 그대로 여는 별도 모드다.

## 실행과 재개

두 A5000과 CPU 0–23을 사용하는 이 호스트에서 비교군 전체를 시작하거나 중단 후 재개한다.

```bash
cd ~/oil_evolve/MLEvolve
mkdir -p ~/myoil/harf/out/nested_oos
tmux new-session -d -s harf_nested_comparison -c "$PWD" 'bash ./run_nested_comparison.sh >> "$HOME/myoil/harf/out/nested_oos/launcher.log" 2>&1'
```

실행기는 중복 기동을 거부한다. 세 DL 모델은 병렬, 이전 HARF 3개는 별도 순차 실행하고, 통계 모델은 CPU에서 처리한다. 비교군의 동시 예측 작업은 GPU당 최대 3개다. Phase 5 본 실험(`runs/20261212_104127_harf_nested_oos_120step`)은 이 스크립트가 시작하거나 중지하지 않는다. 그 실험의 `splits/val260`과 `logs/baseline_val52.json`이 가리키는 기준 예측이 필요하다.

결과 경로는 `~/myoil/harf/out/nested_oos/<모델>/`이다. `driver.log`, `status.json`에서 오류와 진행을 확인한다. `hpo/hpo_space.json`에 입력·기준 예측·선택 코드 등의 해시를 기록하고 조건이 달라지면 기존 study에 이어 쓰지 않는다. `hpo/optuna.journal`에서 완료한 trial을 재사용한다. 중단된 미완료 작업은 다시 계산될 수 있다. 선택한 설정은 `hpo/hpo_best.json`, 평가 잠금은 `eval/seal_lock.json`, 평가 결과는 `eval.json`에 남는다. 본 실험 행은 본 실험의 `hpo/hpo_best.json`, `eval/metrics.json`에서 직접 읽는다.

## 논문에서 구분할 사항

- 공통 검증은 2017-12-18~2022-12-05의 260개 주별 예측 시점, 유종 4개, 예측 지평 1~4주다. 52주씩 B1~B5로 나누고, B1–2→B3, B1–3→B4, B1–4→B5에서 이전 구간의 선택이 다음 구간에서도 유효한지 확인한다. **val52는 B5 부분 점수**이며 독립적인 최종 평가나 최적화 목적함수가 아니다.
- `AutoHPO`의 공통 transfer score, 모델별 기본값 대비 구간별 성능 저하 및 탐색 경계 벌점, bootstrap에 따른 기본값 유지 규칙을 사용한다. `hpo/nested_transfer.json`에서 사전 지정 초기 후보군과 전체 trial의 사후 분석을 구분한다. 전체 100회를 각 폴드 안에서 따로 실행한 실험은 아니다.
- GRU·iTransformer·TimeXer와 과거 HARF 구조 3개는 모델별 100회 완료(기본값 포함), Optuna TPE seed 0, 2슬롯, 최대 200회 시도다. DL은 기존 v3 탐색 범위를 유지하되 과거 우승 설정으로 시작하지 않는다. AutoETS·AutoARIMA는 전체 이력과 16·52·104·260주, 총 5가지 윈도우를 전수 비교한다. Naive는 튜닝할 값이 없어 기존 예측이 실제 무변화 예측과 일치하는지 검증하고 재채점한다.
- 설정을 고정한 후 2023-01-02~2026-03-16의 168개 예측 시점(2,688행)을 평가한다. DL은 튜닝 seed 1, 최종 seed 1~10의 **손실 평균**을 쓴다. 통계 모델과 HARF, Naive는 단일 예측이다. 순위는 전체·변동·안정 구간의 MAE와 MSE, 총 6개 지표의 순위 평균이다.
- 동일한 검증·선택 규칙을 적용한 **재튜닝 비교**다. 모델별 탐색 공간·계산량과 구조 탐색 비용까지 같지는 않다. 과거 HARF 구조는 기존 실험에서 선택되었고 eval168도 이전 연구에 사용되었으므로 새로 확보한 완전 블라인드 테스트라고 해석하지 않는다. 기존 CSV와 본 실험의 `eval/metrics.json` 안 `baselines`는 예전 비교군을 포함할 수 있으므로 새 비교표의 출처로 사용하지 않는다.
