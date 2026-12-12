"""The search is restricted to the 14 allowed variables: data14 holds only them, prompts and seed name no others."""

from __future__ import annotations

import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import _load_cfg
from harf_runtime.constants import ALLOWED_VARIABLES, OIL_TARGETS

DATA, DATA14 = ROOT / "harf_task" / "data", ROOT / "harf_task" / "data14"
FULL_COLUMNS = set(pd.read_csv(DATA / "df.csv", nrows=0).columns) - {"dt"}
OTHER = FULL_COLUMNS - set(ALLOWED_VARIABLES)
PROMPTS = [
    "harf_task/description.md", "harf_task/description_fair.md", "agents/prompts/harf_rules.py", "agents/draft_agent.py", "agents/improve_agent.py",
    "agents/aggregation_agent.py", "agents/evolution_agent.py", "agents/prompts/impl_guideline.py",
]


def test_allowed_variables():
    assert len(ALLOWED_VARIABLES) == len(set(ALLOWED_VARIABLES)) == 14
    assert set(OIL_TARGETS) <= set(ALLOWED_VARIABLES) <= FULL_COLUMNS


def test_data14_is_the_full_data_restricted_to_the_14():
    small = pd.read_csv(DATA14 / "df.csv", dtype=str, keep_default_na=False)
    full = pd.read_csv(DATA / "df.csv", dtype=str, keep_default_na=False)
    assert list(small.columns) == ["dt", *ALLOWED_VARIABLES]
    pd.testing.assert_frame_equal(small, full[small.columns])
    assert (DATA14 / "fold_table.csv").resolve() == (DATA / "fold_table.csv").resolve()


def test_config_uses_data14_and_the_fair_seed():
    cfg = _load_cfg(use_cli_args=False)
    assert Path(str(cfg.data_dir)).name == Path(str(cfg.source_data_dir)).name == "data14"
    assert cfg.init_solution.node_id == cfg.agent.ablation_gate.reference == "fair_base"
    assert Path(str(cfg.init_solution.path)).name == "seed_harf_fair_baseline.py"
    assert Path(str(cfg.desc_file)).name == "description_fair.md"
    assert cfg.pipeline.fair_val52_only and cfg.pipeline.require_hpo_contract


def _named_columns(text: str) -> set[str]:
    return {tok for tok in re.findall(r"[A-Za-z0-9_]+", text) if tok in OTHER}


def test_prompts_name_no_other_column():
    for rel in PROMPTS:
        assert not _named_columns((ROOT / rel).read_text()), rel


def test_seed_reads_only_allowed_columns():
    for name in ("seed_harf_fair_baseline.py", "seed_harf_prone14_sub.py"):
        code = (ROOT / "harf_task" / name).read_text()
        body = code.split('"""', 2)[2]  # the docstring names what was removed
        assert not _named_columns(body), name
        assert "Idx_SnPVIX" in body and "OVX" not in body


def _monitor():
    import importlib.util
    spec = importlib.util.spec_from_file_location("harf_monitor", ROOT / "tools" / "monitor.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _tui_run(runs: Path, name: str, data: str, ids: list[str], config: bool = True):
    import json
    logs = runs / name / "logs"
    logs.mkdir(parents=True)
    if config:
        (logs / "config.yaml").write_text(f"data_dir: !!python/object/apply:pathlib.PosixPath\n- /x/harf_task/{data}\n")
    nodes = [{"id": i, "stage": "draft", "step": k, "is_buggy": False, "metric": {"value": 3.5}, "feasible": True}
             for k, i in enumerate(ids, 1)]
    (logs / "journal.json").write_text(json.dumps({"nodes": nodes, "node2parent": {}}))


def test_tui_shows_only_runs_with_the_live_runs_variables(tmp_path, monkeypatch):
    m = _monitor()
    monkeypatch.setattr(m, "RUNS", tmp_path)
    _tui_run(tmp_path, "20261201_000000_harf_old", "data", ["a", "b"])
    _tui_run(tmp_path, "20261202_000000_harf_new", "data14", ["c"])
    _tui_run(tmp_path, "20261203_000000_harf_resumed", "data14", ["c", "d"])
    run = tmp_path / "20261203_000000_harf_resumed"
    snap, history = m.Snapshot(run), m.History(run, m.RunTable())
    snap.poll()
    data = history.current_data(snap.config)
    assert data == "data14" and m.variables_label(data) == "14 variables"
    nodes, starts, total = history.combined(snap.nodes, snap.parents, data)
    assert [n["id"] for n in nodes] == ["c", "d"] and len(starts) == 2 and total == 2
    history.every = True
    nodes, _, total = history.combined(snap.nodes, snap.parents, data)
    assert [n["id"] for n in nodes] == ["a", "b", "c", "d"] and total == 4


def test_tui_fair_run_is_compared_with_its_own_seed(tmp_path, monkeypatch):
    import json
    import math

    m = _monitor()
    monkeypatch.setattr(m, "RUNS", tmp_path)
    _tui_run(tmp_path, "20261202_000000_harf_old", "data14", ["a"])
    _tui_run(tmp_path, "20261203_000000_harf_fair", "val52", ["fair_base", "b"])
    run = tmp_path / "20261203_000000_harf_fair"
    snap, history = m.Snapshot(run), m.History(run, m.RunTable())
    snap.poll()
    data = history.current_data(snap.config)
    assert data == "val52" and m.variables_label(data) == "14 variables on val52"
    assert [n["id"] for n in history.combined(snap.nodes, snap.parents, data)[0]] == ["fair_base", "b"]
    m.set_base(run, data)  # the seed has not run yet
    assert math.isnan(m.BASE["full"]) and m.base_ref() is None and m.delta_text(3.5, m.BASE["full"]).plain == "-"
    (run / "logs" / "baseline_val52.json").write_text(json.dumps({"node_id": "fair_base", "metrics": {
        "mae_all": 5.0, "rmse_all": 8.0, "volatile_mae": 12.0, "volatile_rmse": 14.0, "mae_h1": 3.0,
        "mae_Com_DubaiOil": 4.0}}))
    (run / "pipeline_state.json").write_text(json.dumps({"stage": "hpo", "stages": {"hpo": {"status": "running"}}}))
    m.set_base(run, data)
    assert (m.BASE["full"], m.BASE["volatile"], m.BASE["h1"], m.BASE["Dubai"]) == (5.0, 12.0, 3.0, 4.0)
    assert m.variables_label("val260") == "14 variables on val260"
    m.set_base(run, "val260")
    assert (m.BASE["full"], m.BASE["volatile"], m.BASE["h1"], m.BASE["Dubai"]) == (5.0, 12.0, 3.0, 4.0)
    assert m.stage_text(run) == "stage: HPO (0 trials run)"
    log = m.LogTail(None)
    from rich.console import Console
    for layout in (m.build(snap, log, history), m.build_history(snap, log, history, history.table)):
        Console(width=200, height=60, file=open("/dev/null", "w")).print(layout)
    m.set_base(run, "data14")
    assert m.BASE["full"] == m.C.BASELINE_FULL_MAE


def test_tui_reads_the_gate_lines_of_fair_and_older_runs():
    m = _monitor()
    fair = m.GATE_RE.search("val52 Full MAE 5.100000 -> 5.050000 (P better 62%)")
    nested = m.GATE_RE.search("val52 Full MAE 5.100000 -> 5.050000 (P better 62%) | pre208 5.0000->4.9000 "
                              "(P 75%) | transfer 1.1000->1.0500 (OOS P 70%, OOS rank 2.00, rank_drop 0.00)")
    old = m.GATE_RE.search("val52 Full MAE 5.1 -> 5.0 (P better 62%); eval Full MAE 3.6 -> 3.5 (P better 90%); "
                           "both periods together P better 91%")
    assert fair.groups() == ("5.050000", "62", None, None, None) and old.groups() == ("5.0", "62", "3.5", "90", "91")
    assert nested.groups() == fair.groups()


def test_tui_reports_val52_mae_and_hpo_progress_for_nested_runs(tmp_path):
    import json

    m = _monitor()
    logs = tmp_path / "logs"
    logs.mkdir()
    (logs / "baseline_val52.json").write_text(json.dumps({"metrics": {"mae_all": 5.8, "val52_mae": 5.1}}))
    m.set_base(tmp_path, "val260")
    assert m.base_ref() == 5.1

    node = {"data": "val260", "is_buggy": False, "metric": {"value": 0.88}, "raw_mae": 4.9,
            "_term_out": ["[VERIFIED HARF METRICS]\n Metric | pre208 | val52\n"
                          " MAE_full | 4.2 | 4.9\n RMSE_full | 7.1 | 7.8\n MAE_volatile | 10.5 | 11.1\n"]}
    assert m.node_score(node) == 4.9
    assert m.node_metrics(node) == {"full": 4.9, "rmse": 7.8, "volatile": 11.1}

    (tmp_path / "pipeline_state.json").write_text(json.dumps({"stage": "hpo"}))
    completed = tmp_path / "hpo" / "trials" / "t_0000" / "val260_run"
    completed.mkdir(parents=True)
    (completed / "result.json").write_text("{}")
    assert m.stage_text(tmp_path) == "stage: HPO (1 trials run)"


def test_tui_starting_run_takes_the_previous_runs_variables(tmp_path, monkeypatch):
    m = _monitor()
    monkeypatch.setattr(m, "RUNS", tmp_path)
    _tui_run(tmp_path, "20261202_000000_harf_new", "data14", ["c"])
    history = m.History(tmp_path / "20261203_000000_harf_starting", m.RunTable())
    assert history.current_data({}) == "data14"
