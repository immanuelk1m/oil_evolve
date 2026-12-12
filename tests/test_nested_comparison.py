"""Integration checks for Phase 5 comparison studies, without training neural networks."""
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hpo.auto_hpo import boundary_hits
from hpo import nested_comparison as nc


def test_conditional_boundary_penalty_counts_active_axes_only():
    specs = {'layers': {'kind': 'int', 'low': 1, 'high': 3},
             'dropout': {'kind': 'float', 'low': 0, 'high': 0.4, 'condition': {'param': 'layers', 'in': [2, 3]}}}
    assert [hit['param'] for hit in boundary_hits({'layers': 1}, specs)] == ['layers']
    assert [hit['param'] for hit in boundary_hits({'layers': 2, 'dropout': 0.4}, specs)] == ['dropout']


@pytest.mark.parametrize('model', ['GRU', 'TimeXer', 'AutoETS', *nc.HIST])
def test_selection_and_sealed_resume(tmp_path, monkeypatch, model):
    job = nc.Comparison(model, out=tmp_path)
    if model not in nc.STAT:
        job.opt.trials = 3
    calls = []

    def predict(name, params, seed, split, folder, gpu):
        if name in nc.DL_MODELS:
            nc.dl.resolve(name, params)
        elif name in nc.HIST:
            nc.historical.render(name.removeprefix('HARF_'), params)
        calls.append((split, params, seed))
        truth = nc.load_truth(split / 'df.csv', split / 'fold_table.csv')
        if split == job.full:
            assert (job.root / 'hpo_best.json').exists()
            # Opposite errors cancel in an ensemble but not in the mean of losses.
            prices = truth.actual_price + (-1) ** seed
        else:
            assert split == job.split and seed == 1
            prices = truth.origin_price
        folder.mkdir(exist_ok=True, parents=True)
        path = folder / 'predictions.csv'
        truth[nc.KEYS].assign(pred_price=prices).to_csv(path, index=False)
        return path

    monkeypatch.setattr(nc, 'predict', predict)
    job.run_model()
    result = json.loads((job.run_dir / 'eval.json').read_text())
    assert result['n'] == (10 if model in nc.DL_MODELS else 1)
    assert result['rows'] == 2688 and result['metrics']['MAE_full'] == pytest.approx(1)
    assert job.read('hpo_best.json')['finished'] == job.opt.trials
    if model in nc.STAT:
        assert [p['window'] for s, p, _ in calls if s == job.split] == nc.WINDOWS
    assert set(job.read('nested_transfer.json')['folds']) == {'F1', 'F2', 'F3'}
    previous = len(calls)
    job.run_model()
    assert len(calls) == previous
    job.opt.trials += 1
    with pytest.raises(RuntimeError, match='Study identity changed'):
        job.run_model()
