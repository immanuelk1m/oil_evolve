"""Phase 5 comparison studies. Run from MLEvolve: .venv/bin/python -m hpo.nested_comparison GRU

One exclusive, resumable study per model. Never append these results to the legacy board.
The split and normalization reference are the actual Phase 5 artifacts, not per-model substitutes.
"""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd
from optuna.trial import TrialState

from engine import baseline_val52
from engine.splits import verify_sealed_workspace
from harf_runtime import constants as C
from hpo import nested_historical as historical
from hpo.auto_hpo import FULL_SUBMISSION, ML, AutoHPO, Options
from hpo.sealed_eval import DL_MODELS, DL_SEEDS, errors_of, open_seal, score_row, volatile_flags
from hpo.solution_run import KEYS, load_truth, read_submission, sha256, write_json

HARF = Path.home() / 'myoil/harf'
OUT = HARF / 'out/nested_oos'
PHASE5 = ML / 'runs/20261212_104127_harf_nested_oos_120step'
FULL = ML / 'harf_task/data14'
STAT = ('AutoETS', 'AutoARIMA')
WINDOWS = ['all', '16', '52', '104', '260']  # nominal choices: 'all' is not a numeric lower bound
HIST = tuple('HARF_' + x for x in historical.ROOTS)
MODELS = ('Naive', *STAT, *DL_MODELS, *HIST)
sys.path.insert(0, str(HARF / 'analysis'))
import nested_dl as dl  # noqa: E402


def specification(model):
    if model in DL_MODELS:
        return dl.defaults(model), dl.space(model), {'adapter': sha256(Path(dl.__file__)),
                                                     'v3': sha256(Path(dl.v3.__file__))}
    if model in STAT:
        return {'window': 'all'}, {'window': {'kind': 'cat', 'choices': WINDOWS}}, {
            'adapter': sha256(HARF / 'analysis/nested_stat.py')}
    if model == 'Naive':
        return {}, {}, {}
    node = model.removeprefix('HARF_')
    # Freeze the original, pre-tuning active axes, not the old winning values.
    axes = json.loads((historical.ROOTS[node] / 'hpo_space.json').read_text())['space']
    space = historical.space(node)
    return historical.defaults(node), {k: space[k] for k in axes}, {
        **historical.provenance(node), 'adapter': sha256(Path(historical.__file__))}


@contextmanager
def gpu_slot(gpu):
    """Share three worker slots per GPU across all comparison studies, separate from evolution."""
    while True:
        for slot in range(3):
            with (OUT / f'gpu_{gpu}_{slot}.lock').open('a') as lock:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                yield
                return
        time.sleep(2)


def predict(model, params, seed, split, folder, gpu):
    folder.mkdir(parents=True, exist_ok=True)
    if model in (*DL_MODELS, *HIST):
        with gpu_slot(gpu):
            if model in DL_MODELS:
                return dl.predict(model, params, seed, split, folder, gpu)
            if (folder / 'submission.csv').exists():
                # Preserve unvalidated output from an interrupted validation or evaluation worker.
                folder.rename(folder.with_name(f'{folder.name}_interrupted_{folder.stat().st_mtime_ns}'))
            return historical.predict(model.removeprefix('HARF_'), params, seed, split, folder, gpu)
    path = folder / 'predictions.csv'
    if model == 'Naive':
        truth = load_truth(split / 'df.csv', split / 'fold_table.csv')
        truth.rename(columns={'origin_price': 'pred_price'})[[*KEYS, 'pred_price']].to_csv(path, index=False)
    elif model in STAT:
        window = params['window']
        command = [HARF.parent / '.venv/bin/python', HARF / 'analysis/nested_stat.py', model,
                   '0' if window == 'all' else window, split, path]
        with (folder / 'worker.log').open('w') as log:
            subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True,
                           env=dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
                                    MKL_NUM_THREADS='1', NUMBA_NUM_THREADS='1'))
    else:
        raise ValueError(model)
    return path


class Comparison(AutoHPO):
    """Adapt the forecaster, not Phase 5's objective, bootstrap, or nested transfer audit."""

    def __init__(self, model, out=OUT, phase5=PHASE5, full=FULL, slots=2, first_gpu=0):
        self.model = model
        self.default, self.axes, self.source_info = specification(model)
        trials = len(WINDOWS) if model in STAT else 100 if self.axes else 1
        super().__init__(out / model, full, Options(trials=trials, slots=slots))
        self.split, self.is_nested = phase5 / 'splits/val260', True
        self.phase5, self.first_gpu = phase5, first_gpu
        self._progress_lock = threading.Lock()
        self.completed = 0

    def contract(self):
        return self.default, self.axes

    def status(self, state, message, completed=None, total=None):
        write_json(self.run_dir / 'status.json', dict(state=state, message=message,
                   completed=self.completed if completed is None else completed,
                   total=self.opt.trials if total is None else total))
        self.log(f'{self.model} {state}: {message}')

    def setup(self):
        verify_sealed_workspace(self.split)
        self.manifest = json.loads((self.split / 'manifest.json').read_text())
        if self.manifest['mode'] != 'val260_nested':
            raise ValueError('Phase 5 val260 required')
        self._load_grid()
        seed = baseline_val52.load_submission_path(self.phase5 / 'logs')
        if seed is None:
            raise RuntimeError('Missing Phase 5 reference; refusing per-model normalization')
        self.reference = super()._align_predictions(read_submission(seed), seed)
        spec = {'model': self.model, 'space': self.axes, 'default': self.default, 'source': self.source_info,
                'trials': self.opt.trials, 'seed': self.opt.seed, 'split': self.manifest, 'seed_sha256': sha256(seed),
                'protocol': 'phase5-nested-v1', 'scorer_sha256': sha256(ML / 'engine/nested_oos.py'),
                'selection_sha256': sha256(ML / 'hpo/auto_hpo.py')}
        old = self.read('hpo_space.json')
        if old is not None and old != json.loads(json.dumps(spec)):
            raise RuntimeError('Study identity changed; do not mix trials across revisions')
        if old is None:
            write_json(self.root / 'hpo_space.json', spec)
        baseline_val52.save(self.run_dir / 'logs', 'fair_base', {}, seed)
        self.identity = sha256(self.root / 'hpo_space.json')

    def _align_predictions(self, frame, path):
        # Unconstrained statistical and neural forecasts can be negative (WTI in April 2020).
        # Keep their raw errors; do not clip or discard poor forecasts.
        if self.model not in (*STAT, *DL_MODELS):
            return super()._align_predictions(frame, path)
        pred = frame.set_index(KEYS, verify_integrity=True)['pred_price']
        values = pred.reindex(self._grid.index).to_numpy(float)
        if len(pred) != len(self._grid) or not np.isfinite(values).all():
            raise ValueError(f'{path}: missing, extra or non-finite predictions')
        return values

    def launch(self, group, name, params, *, slot=0, **kwargs):
        folder = self.root / group / name
        folder.mkdir(parents=True, exist_ok=True)
        dest = folder / FULL_SUBMISSION
        if group == 'trials' and params == self.default:
            shutil.copyfile(self.root / 'space/DEFAULT' / FULL_SUBMISSION, dest)
        else:
            job = folder / 'val260_run'
            marker = folder / 'validated.json'
            cached = self.read(str(marker.relative_to(self.root)))
            if cached:
                if cached != {'params': json.loads(json.dumps(params)), 'sha256': sha256(dest)}:
                    raise ValueError(f'Invalid cache at {folder}')
            else:
                try:
                    raw = predict(self.model, params, 1, self.split, job, (self.first_gpu + slot) % 2)
                except subprocess.CalledProcessError:
                    if group != 'trials' or self.model in STAT:
                        raise
                    self.log(f'FAILED {job}: see worker log')
                    return None
                p = read_submission(raw)[[*KEYS, 'pred_price']]
                self._align_predictions(p, raw)
                p.to_csv(dest, index=False)
                write_json(marker, {'params': params, 'sha256': sha256(dest)})
        frame = read_submission(dest)
        self._align_predictions(frame, dest)
        frame.loc[frame.origin_date >= C.VAL52_START].to_csv(folder / 'submission.csv', index=False)
        return folder / 'submission.csv'

    def _record_trial(self, folder, submission, params, space):
        score = super()._record_trial(folder, submission, params, space)
        if score is not None:
            with self._progress_lock:
                self.completed += 1
                self.status('tuning', f'{folder.name} · objective {score:.5f}')
        return score

    def _window_grid(self):
        # Enumerate all five choices exactly once. Register them in the same journal as TPE.
        study = self._study()
        for t in study.get_trials(states=(TrialState.RUNNING,)):
            study.tell(t.number, state=TrialState.FAIL)
        seen = {t.params['window'] for t in study.get_trials(states=(TrialState.COMPLETE,))}
        for window in WINDOWS:
            if window in seen:
                continue
            params = {'window': window}
            if not study.get_trials(states=(TrialState.WAITING,)):
                study.enqueue_trial(params)
            trial = study.ask()
            if trial.suggest_categorical('window', WINDOWS) != window:
                raise RuntimeError('Unexpected window in journal')
            folder = self.root / 'trials' / f't_{trial.number:04d}'
            submission = self.launch('trials', folder.name, params)
            study.tell(trial, self._record_trial(folder, submission, params, self.axes))

    def select(self):
        best = self.read('hpo_best.json')
        if best is not None:
            if best['study_sha256'] != self.identity:
                raise ValueError('Selected parameters belong to a different study')
            return best
        if (self.run_dir / 'eval/seal_lock.json').exists():
            raise RuntimeError('Missing frozen HPO after evaluation was opened')
        if self.axes:
            self.completed = len(self._study().get_trials(states=(TrialState.COMPLETE,)))
        self.status('tuning', 'val260 · 기본 설정 및 공통 기준 예측 확인')
        self.launch('space', 'DEFAULT', self.default)
        self._load_objective()
        if not np.array_equal(self._seed_pred, self.reference):
            raise RuntimeError('Phase 5 normalization mismatch')
        if self.model in STAT:
            self._window_grid()
        elif self.axes:
            self.tune()
        best = self._nested_best(self.axes, self.default)
        best.update(default_params=self.default, study_sha256=self.identity, model=self.model,
                    sampler='grid' if self.model in STAT else 'Optuna TPE seed 0' if self.axes else 'fixed')
        write_json(self.root / 'hpo_best.json', best)
        return best

    def evaluate(self, best):
        df, folds = self.full / 'df.csv', self.full / 'fold_table.csv'
        if (sha256(df), sha256(folds)) != (self.manifest['source_df_sha256'], self.manifest['source_fold_table_sha256']):
            raise ValueError('Evaluation files differ from the Phase 5 source')
        out = self.run_dir / 'eval'
        seeds = list(DL_SEEDS) if self.model in DL_MODELS else [1]
        seal = open_seal(out / 'seal_lock.json', {'study': self.identity, 'best': sha256(self.root / 'hpo_best.json')},
                         {'params': best['params'], 'seeds': seeds})
        if (self.run_dir / 'eval.json').exists():
            return
        truth = load_truth(df, folds)
        if len(truth) != C.EVAL168_ROWS or truth.origin_date.iloc[0] != C.VAL_FIRST_EVAL:
            raise ValueError('Expected the full eval168 grid')
        volatile, _ = volatile_flags(pd.read_csv(df), truth)
        self.status('evaluating', 'eval168 · 고정 파라미터', 0, len(seeds))

        def one(seed):
            folder = out / f'seed_{seed}'
            path = folder / 'submission.csv'
            marker = folder / 'validated.json'
            if marker.exists():
                if json.loads(marker.read_text())['sha256'] != sha256(path):
                    raise ValueError(f'Changed evaluation cache: {folder}')
            else:
                folder.mkdir(parents=True, exist_ok=True)
                if self.model == 'Naive':
                    raw = HARF / 'out/harf_hpo/naive_submission.csv'
                else:
                    raw = predict(self.model, best['params'], seed, self.full, folder / 'run',
                                  (self.first_gpu + seed - 1) % 2)
                shutil.copyfile(raw, path)
            frame = read_submission(path)
            if len(frame) != len(truth):
                raise ValueError(f'{path}: incomplete evaluation')
            error = errors_of(frame, truth)
            if self.model == 'Naive' and not np.allclose(error, truth.origin_price - truth.actual_price, rtol=0, atol=1e-8):
                raise ValueError('Not a no-change forecast')
            write_json(marker, {'sha256': sha256(path), 'metrics': score_row(error, volatile)})
            return error

        errors = []
        with ThreadPoolExecutor(self.opt.slots) as pool:
            for error in pool.map(one, seeds):
                errors.append(error)
                self.status('evaluating', 'eval168 · seed별 손실 집계', len(errors), len(seeds))
        result = dict(model=self.model, n=len(seeds), rows=len(truth), seal=seal,
                      metrics=score_row(np.array(errors), volatile))
        write_json(self.run_dir / 'eval.json', result)

    def run_model(self):
        self.run_dir.mkdir(parents=True, exist_ok=True)
        with (self.run_dir / 'study.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            try:
                self.setup()
                best = self.select()
                self.evaluate(best)
                self.status('done', f"선택 trial {best['trial']} · eval168 완료", self.opt.trials)
            except Exception as exc:
                self.status('failed', f'{type(exc).__name__}: {exc}')
                raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', choices=MODELS)
    parser.add_argument('--first-gpu', type=int, choices=(0, 1), default=0)
    parser.add_argument('--slots', type=int, choices=(1, 2), default=2)
    args = parser.parse_args()
    Comparison(args.model, first_gpu=args.first_gpu, slots=args.slots).run_model()
