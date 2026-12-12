"""Preserve unpenalized nested transfer measurements across validation and resume."""

import json
from types import SimpleNamespace

import pytest

from agents import result_parse_agent
from engine.search_node import Journal, SearchNode
from utils import serialize
from utils.metric import MetricValue


@pytest.mark.parametrize("feasible", [True, False])
def test_nested_validation_preserves_unpenalized_transfer_score(
    tmp_path, monkeypatch, feasible
):
    node = SearchNode(code="pass", stage="draft", _term_out=[], analysis="")
    agent = SimpleNamespace(
        cfg=SimpleNamespace(workspace_dir=tmp_path, data_dir=tmp_path)
    )
    validation = {
        "execution_valid": True,
        "feasible": feasible,
        "search_score": 1.05,
        "metrics": {"val52_mae": 6.28, "nested_transfer": {"transfer_score": 1.01}},
    }
    monkeypatch.setattr(
        result_parse_agent,
        "_validate_against_seed",
        lambda *a, **kw: (validation, None),
    )
    monkeypatch.setattr(
        result_parse_agent, "format_harf_metrics_summary", lambda *a, **kw: "verified"
    )

    result_parse_agent._validate_format_with_retry(agent, node)

    assert node.transfer_score == 1.01
    assert node.search_score == 1.05
    assert node.raw_mae == 6.28
    assert node.feasible is feasible


def test_non_nested_validation_has_no_transfer_score(tmp_path, monkeypatch):
    node = SearchNode(code="pass", stage="draft", _term_out=[], analysis="")
    agent = SimpleNamespace(
        cfg=SimpleNamespace(workspace_dir=tmp_path, data_dir=tmp_path)
    )
    validation = {
        "execution_valid": True,
        "feasible": True,
        "search_score": 6.28,
        "metrics": {"mae_all": 6.28},
    }
    monkeypatch.setattr(
        result_parse_agent,
        "_validate_against_seed",
        lambda *a, **kw: (validation, None),
    )
    monkeypatch.setattr(
        result_parse_agent, "format_harf_metrics_summary", lambda *a, **kw: "verified"
    )

    result_parse_agent._validate_format_with_retry(agent, node)

    assert node.transfer_score is None
    assert node.search_score == node.raw_mae == 6.28


def test_journal_roundtrip_keeps_transfer_score_separate_from_gate_score():
    node = SearchNode(
        code="pass",
        stage="draft",
        transfer_score=1.01,
        search_score=1.074,
        metric=MetricValue(1.074, maximize=False),
        feasible=False,
    )
    journal = Journal(nodes=[node])

    saved = serialize.dumps_json(journal)
    restored = serialize.loads_json(saved, Journal).nodes[0]

    assert restored.transfer_score == 1.01
    assert restored.search_score == restored.metric.value == 1.074
    assert restored.feasible is False


def test_legacy_journal_does_not_infer_transfer_from_penalized_score():
    journal = Journal(
        nodes=[
            SearchNode(
                code="pass",
                stage="draft",
                search_score=1.074,
                metric=MetricValue(1.074, maximize=False),
            )
        ]
    )
    saved = json.loads(serialize.dumps_json(journal))
    saved["nodes"][0].pop("transfer_score", None)

    restored = serialize.loads_json(json.dumps(saved), Journal).nodes[0]

    assert restored.transfer_score is None
    assert restored.search_score == 1.074
