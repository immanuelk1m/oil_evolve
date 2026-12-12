"""A probe trial must mean the same thing for every shared HPO axis."""

import pytest

from engine.ablation_gate import _probe_params


@pytest.mark.parametrize("count", [5, 11])
def test_shared_axes_survive_insertion_and_reordering(count):
    axes = {
        "HISTORY_LENGTH": {"kind": "cat", "choices": [8, 12, 16, 24, 32, 48, 64, 96]},
        "FIXED_K": {"kind": "int", "low": 1, "high": 10},
        "POINT_DECAY": {"kind": "float", "low": 0.8, "high": 1.0},
        "SCALE": {"kind": "logfloat", "low": 0.1, "high": 10},
        "VOL": {"kind": "band", "low": [0, 2], "width": [1, 3], "high_max": 4},
    }
    extra = {"EXCURSION_RELEVANCE_WEIGHT": {"kind": "float", "low": 0.01, "high": 1.0}}
    expected = _probe_params(axes, count)
    expanded = _probe_params(dict(reversed(axes.items())) | extra, count)
    assert [{k: t[k] for k in axes} for t in expanded] == expected
    assert len({t["POINT_DECAY"] for t in expected}) == count
    assert min(t["FIXED_K"] for t in expected) == 1
    assert max(t["FIXED_K"] for t in expected) == 10


def test_single_sample_fallback_is_key_local():
    common = {"K": {"kind": "int", "low": 1, "high": 5}}
    extra = {"A": {"kind": "int", "low": 1, "high": 9}}
    baseline = _probe_params(common, 1, {"K": 3})
    expanded = _probe_params(common | extra, 1, {"K": 3, "A": 1})
    assert baseline[0]["K"] == expanded[0]["K"] != 3
