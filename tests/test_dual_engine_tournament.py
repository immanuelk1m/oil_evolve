"""The dual engine: Mode 1 <-> Mode 2, the Neon -> Astra -> Neon -> Opus wrapper, the fusion after a moonshot, tool-isolated
CLIs and the routing. No LLM, no GPU."""

from __future__ import annotations

import json
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import llm.cli_backend as cb
from agents import fusion_agent, tournament_agent as T
from config import AnchorConfig, Config, TournamentConfig, _load_cfg
from engine import agent_search
from engine.agent_search import POST_FUSION, AgentSearch
from engine.search_node import Journal, SearchNode
from llm import CLIProviderError
from utils.metric import MetricValue, WorstMetricValue


def _node(name, mae=3.0, parent=None, stage="improve", **kw):
    n = SearchNode(code=f"x = '{name}'\n", stage=stage, parent=parent, id=name, branch_id=1, is_buggy=False, is_valid=True,
                   feasible=True, raw_mae=mae, metric=MetricValue(mae, maximize=False), analysis="a", plan="p", **kw)
    n._term_out = ["OUTPUT OF " + name]
    return n


class FakeGate:
    """The part of the adoption gate the state machine reads."""

    def __init__(self, champion):
        self.champion, self.frontier, self.progress_step, self.last_adoption, self.calm = champion, [], 0, None, {}

    def steps_since_progress(self, agent):
        return max(0, len(agent.journal) - 1 - self.progress_step)

    def measure(self, node):
        return SimpleNamespace(scores={"val52": {"calm_mae": self.calm[node.id]}})

    def adopt(self, agent, node):
        self.last_adoption, self.champion = (node, self.champion), node
        self.progress_step = len(agent.journal) - 1


@pytest.fixture
def search(tmp_path):
    """An AgentSearch with a seed champion and nothing else."""
    s = AgentSearch.__new__(AgentSearch)
    s.cfg = SimpleNamespace(log_dir=tmp_path / "logs", workspace_dir=tmp_path)
    s.scfg = SimpleNamespace(tournament=TournamentConfig(), anchor=AnchorConfig(use=True))
    s.journal, s.data_preview, s.best_node = Journal(), "preview", None
    s.virtual_root = SearchNode(code="", stage="root", metric=WorstMetricValue())
    s.journal.append(s.virtual_root)
    champ = _node("champ", 3.0, s.virtual_root, stage="draft")
    s.journal.append(champ)
    s.ablation_gate = FakeGate(champ)
    s.ablation_gate.progress_step = 1
    s.branch_all_nodes = {1: [champ]}
    s._init_tournament()
    return s


def _fail(search, n):
    """`n` Mode 1 steps without progress."""
    for _ in range(n):
        search.journal.append(_node(f"m{len(search.journal)}", 3.1))


def _finish(search, job, error=None):
    if error is None:
        search.journal.append(_node(f"t{len(search.journal)}", 3.1))
    search._finish_mode2_job(job, error)


# =========================================================================== 1. Mode 1 -> Mode 2 -> Mode 1

def test_mode_2_starts_after_the_plateau_with_three_slots(search):
    _fail(search, 5)
    assert not search.should_start_tournament() and search._next_mode2_job() is None
    _fail(search, 1)
    assert search.should_start_tournament()
    jobs = [search._next_mode2_job() for _ in range(4)]
    assert [j and j.slot for j in jobs] == ["orthodox_1", "orthodox_2", "moonshot", None]  # the 4th worker: Mode 1
    assert all(j.parent is search.ablation_gate.champion and j.round is jobs[0].round for j in jobs[:3])
    assert jobs[0].round.id == 1 and not search.should_start_tournament()  # one round at a time
    state = json.loads((search.cfg.log_dir / "tournament_state.json").read_text())
    assert state["mode"] == "mode2_tournament" and set(state["slots"].values()) == {"running"}


def test_an_adoption_returns_to_mode_1_at_once(search):
    _fail(search, 6)
    first, second = search._next_mode2_job(), search._next_mode2_job()
    winner = _node("winner", 2.9)
    search.journal.append(winner)
    search.ablation_gate.adopt(search, winner)
    search._finish_mode2_job(first)
    assert search.steps_since_progress() == 0 and search._tournament_active is None
    assert search._next_mode2_job() is None  # the moonshot nobody had started is dropped
    _finish(search, second)                  # a slot that ends after its round does nothing
    assert search._tournament_active is None
    assert json.loads((search.cfg.log_dir / "tournament_state.json").read_text())["mode"] == "mode1"
    _fail(search, 5)                         # five more: six steps since the adoption
    assert (job := search._next_mode2_job()).round.id == 2 and job.parent is winner


def test_progress_of_another_worker_ends_the_round_too(search):
    _fail(search, 6)
    search._next_mode2_job()
    mode1 = _node("mode1_win", 2.9)
    search.journal.append(mode1)
    search.ablation_gate.adopt(search, mode1)
    assert search._next_mode2_job() is None and search._tournament_queue == []


def test_a_round_without_adoption_cools_down(search):
    _fail(search, 6)
    jobs = [search._next_mode2_job() for _ in range(3)]
    for job in jobs[:2]:
        _finish(search, job)
    assert search._tournament_active is not None
    search._finish_mode2_job(jobs[2], ValueError("no usable plan"))  # a failed slot counts as finished
    assert search._tournament_active is None
    for _ in range(3):
        assert search._next_mode2_job() is None and search.steps_since_progress() >= 6
        _fail(search, 1)
    assert search._next_mode2_job().round.id == 2


def test_provider_failures_put_the_slot_back(search):
    _fail(search, 6)
    job = search._next_mode2_job()
    _finish(search, job, CLIProviderError("limit", backend="codex", kind="rate_limit"))
    assert search._tournament_active is job.round and job.round.slots["orthodox_1"] == "queued"
    assert [search._next_mode2_job().slot for _ in range(3)] == ["orthodox_2", "moonshot", "orthodox_1"]


def test_switched_off_or_without_a_champion_there_is_no_mode_2(search):
    _fail(search, 10)
    search.scfg.tournament.use = False
    assert search._next_mode2_job() is None
    search.scfg.tournament.use = True
    search.ablation_gate.champion.is_buggy = True
    assert search._next_mode2_job() is None
    search.ablation_gate = None
    assert not search.should_start_tournament()


def test_resumed_runs_continue_the_round_numbers(search):
    search.journal.append(_node("old", 3.1, tournament_round=4, tournament_slot="moonshot"))
    _fail(search, 6)
    assert search._next_mode2_job().round.id == 5


def test_parallel_workers_get_each_slot_once(search, monkeypatch):
    """Through step(): four workers at the plateau run the three slots and one Mode 1 step at the same time."""
    _fail(search, 6)
    ran, briefs, together = [], [], threading.Barrier(4, timeout=10)
    champ, best = search.ablation_gate.champion, search.ablation_gate.champion
    search.best_node = best

    def brief(agent, champion):
        briefs.append(champion.id)
        time.sleep(0.05)
        return "BRIEF"

    def run_slot(agent, champion, slot, round_id, get_brief):
        assert get_brief() == "BRIEF"
        ran.append((slot, champion.id, round_id))
        together.wait()  # all four run at once, or this times out
        return _node(f"n_{slot}", 3.1, champion, stage=f"tournament_{slot}")

    def mode1(agent, parent):
        ran.append(("mode1", parent.id, None))
        together.wait()
        return _node("n_mode1", 3.1, parent)

    monkeypatch.setattr(T, "build_neon_brief", brief)
    monkeypatch.setattr(T, "run_slot", run_slot)
    monkeypatch.setattr(agent_search.node_selection, "select_with_soft_switch", lambda a: champ)
    monkeypatch.setattr(agent_search.improve_agent, "run", mode1)
    monkeypatch.setattr(agent_search.evaluation, "backpropagate", lambda *a, **k: None)
    monkeypatch.setattr(agent_search.solution_manager, "update_best_solution", lambda *a: None)
    monkeypatch.setattr(agent_search, "is_branch_stagnant", lambda *a, **k: False)
    search.acfg = SimpleNamespace(steps=100)
    search.scfg.escalate_after, search.scfg.branch_stagnation_threshold = 99, 3
    search._review_candidate = lambda node: None
    search._skip_unchanged_candidate = lambda node: False

    def execute(node, parent, cb_):
        search.journal.append(node)
        return node, False

    search._execute_and_register = execute
    with ThreadPoolExecutor(4) as pool:
        assert [f.result() for f in [pool.submit(search.step, None, None) for _ in range(4)]] == [search.virtual_root] * 4
    assert sorted(ran, key=str) == sorted([("mode1", "champ", None)] + [(s, "champ", 1) for s in T.SLOTS], key=str)
    assert briefs == ["champ"]  # made once, shared
    assert search._tournament_active is None and search._last_tournament_end_step >= 10


def test_a_failing_slot_gives_its_child_back(search, monkeypatch):
    _fail(search, 6)
    champ = search.ablation_gate.champion
    monkeypatch.setattr(T, "build_neon_brief", lambda *a: (_ for _ in ()).throw(ValueError("no brief")))
    monkeypatch.setattr(agent_search.evaluation, "backpropagate", lambda *a, **k: None)
    champ.is_terminal = True  # a tournament expands the champion even when the tree search has closed it
    with pytest.raises(ValueError, match="no brief"):
        search.step(None, None)
    assert champ.expected_child_count == 0 and search._tournament_active.slots["orthodox_1"] == "failed"


def test_node_fields_default_to_mode_1_in_old_journals(tmp_path):
    from utils.serialize import dump_json, load_json

    journal = Journal()
    root = SearchNode(code="", stage="root", metric=WorstMetricValue())
    journal.append(root)
    journal.append(_node("a", parent=root, stage="tournament_moonshot", engine_mode="mode2_tournament",
                         tournament_round=2, tournament_slot="moonshot"))
    path = tmp_path / "journal.json"
    dump_json(journal, path)
    node = load_json(path, Journal).nodes[1]
    assert (node.engine_mode, node.tournament_round, node.tournament_slot) == ("mode2_tournament", 2, "moonshot")
    old = json.loads(path.read_text())
    for n in old["nodes"]:
        for key in ("engine_mode", "tournament_round", "tournament_slot"):
            n.pop(key)
    path.write_text(json.dumps(old))
    node = load_json(path, Journal).nodes[1]
    assert (node.engine_mode, node.tournament_round, node.tournament_slot) == ("mode1", None, None)
    with pytest.raises(ValueError, match="Invalid stage"):
        SearchNode(code="", stage="tournament_nonsense")


# =========================================================================== 2. Neon -> Astra -> Neon -> Opus

SPEC = {"hypothesis": "h", "mechanism_spec": "score = corr - 0.5 * overlap", "generalization_rationale": "SPREAD MEAN-REVERTS",
        "params_to_expose": [{"name": "W", "default": "0.5", "hpo_space": "float 0..1"}], "expected_tradeoff": "calm -1%"}
PLAN = {"mode": "surgical", "reason": "because", "module": ["model_design"], "plan": {"model_design": "do it"}}


@pytest.fixture
def engine(monkeypatch, tmp_path):
    """The models, scripted: calls are recorded as (role, schema keys, prompt text)."""
    from omegaconf import OmegaConf

    cfg = OmegaConf.merge(OmegaConf.structured(Config), _load_cfg(use_cli_args=False))
    cfg.workspace_dir = str(tmp_path)
    agent = SimpleNamespace(cfg=cfg, acfg=cfg.agent, scfg=cfg.agent.search, task_desc="TASK", data_preview="PREVIEW",
                            baseline_metrics=None, ablation_gate=SimpleNamespace(frontier=[]), current_step=7,
                            branch_all_nodes={1: []}, global_memory=None,
                            _serialize_prompt=lambda p: str(p))
    calls, answers = [], {}

    def generate(prompt, cfg, json_schema=None, role="coder", **kw):
        calls.append((role, set((json_schema or {}).get("properties", {})), str(prompt)))
        queue = answers.get(role)
        if queue:
            return queue.pop(0)
        if json_schema is not None:
            return json.dumps(SPEC if "mechanism_spec" in json_schema["properties"] else PLAN)
        return "THE BRIEF"

    monkeypatch.setattr(T, "generate", generate)
    monkeypatch.setattr("agents.planner.base_planner.generate", generate)
    return agent, _node("champ", parent=SearchNode(code="", stage="root")), calls, answers


def test_the_brief_is_neons_and_sees_champion_errors_and_memory(engine):
    agent, champ, calls, _ = engine
    _node("tried", 3.2, champ).plan = "TRIED PLAN"
    assert T.build_neon_brief(agent, champ) == "THE BRIEF"
    (role, schema, prompt), = calls
    assert role == "planner" and schema == set()
    for needed in ("TASK", champ.code.strip(), "OUTPUT OF champ", "TRIED PLAN", "ALREADY TRIED"):
        assert needed in prompt


def test_orthodox_1_is_neon_alone(engine):
    agent, champ, calls, _ = engine
    plan = T.plan_orthodox_1(agent, champ, "BRIEF")
    assert [c[0] for c in calls] == ["planner"] and "BRIEF" in calls[0][2]
    assert plan["mode"] == "surgical_complex"  # the scripted "surgical" is not allowed here
    assert "PARAMS" in plan["plan"]["model_design"] and "HPO_SPACE" in plan["plan"]["model_design"]


@pytest.mark.parametrize("make, astra_role, mode", [
    (T.plan_orthodox_2_astra, "hillclimb_astra", "hillclimb"), (T.plan_moonshot_astra, "moonshot_plan", "explore")])
def test_astra_specifies_and_neon_audits(engine, make, astra_role, mode):
    agent, champ, calls, _ = engine
    plan = make(agent, champ, "BRIEF")
    assert [c[0] for c in calls] == [astra_role, "planner"]
    (_, spec_schema, spec_prompt), (_, plan_schema, audit_prompt) = calls
    assert spec_schema == set(T.ASTRA_SPEC_SCHEMA["properties"]) and "Do NOT write code" in spec_prompt
    assert plan_schema == {"mode", "reason", "module", "plan"}
    for needed in (SPEC["mechanism_spec"], "BRIEF", "validation year", "BOTH `PARAMS` and `HPO_SPACE`"):
        assert needed in audit_prompt
    # whatever the models leave out, the plan states the rationale and the contract
    assert plan["mode"] == mode and "SPREAD MEAN-REVERTS" in plan["reason"]
    assert "HPO_SPACE" in plan["plan"]["model_design"]


def test_astras_code_is_refused(engine):
    agent, champ, calls, answers = engine
    coded = json.dumps({**SPEC, "mechanism_spec": "Use this:\ndef build_inputs(i):\n    return 1"})
    answers["hillclimb_astra"] = [coded]
    T.plan_orthodox_2_astra(agent, champ, "BRIEF")  # asked again
    assert [c[0] for c in calls] == ["hillclimb_astra", "hillclimb_astra", "planner"]
    assert "contains code in mechanism_spec" in calls[1][2]
    answers["hillclimb_astra"] = [coded, coded]
    with pytest.raises(ValueError, match="no usable specification"):
        T.plan_orthodox_2_astra(agent, champ, "BRIEF")
    for text in ("```python\nx = 1\n```", "import numpy as np", "from x import y", "class A:\n  pass"):
        with pytest.raises(ValueError, match="contains code"):
            T._checked_spec({**SPEC, "hypothesis": text})
    with pytest.raises(ValueError, match="lacks generalization_rationale"):
        T._checked_spec({**SPEC, "generalization_rationale": " "})
    prose = "from the calm regime,\nimport prices matter: class A of shocks, w = exp(-d / tau)"
    assert T._checked_spec({**SPEC, "hypothesis": prose, "code": "dropped"}).keys() == SPEC.keys()


def test_a_plan_that_does_not_parse_fails_the_slot(engine):
    agent, champ, _, answers = engine
    answers["planner"] = ["not json"] * 3
    with pytest.raises(RuntimeError, match="no usable plan"):
        T.plan_orthodox_1(agent, champ, "BRIEF")


@pytest.mark.parametrize("slot, mode, role", [("orthodox_1", "surgical_complex", "coder_surgical_complex"),
                                              ("orthodox_2", "hillclimb", "coder_hillclimb"),
                                              ("moonshot", "explore", "coder_explore")])
def test_opus_implements_every_slot_at_high_effort(engine, monkeypatch, slot, mode, role):
    agent, champ, _, _ = engine
    seen = {}

    def diff(agent_, plan, stage, **kw):
        seen.update(kw, plan=plan)
        return "PLAN TEXT", "x = 'new'\n"

    monkeypatch.setattr(T, "diff_from_plan", diff)
    plan = {**PLAN, "mode": mode, "parse_success": True}
    node = T.materialize_candidate(agent, champ, plan, slot, 3)
    assert seen["role"] == role and seen["parent_code"] == champ.code and seen["plan"] is plan
    assert cb.resolve_role_config(agent.cfg, role) == ("claude-opus-5-5", "high", "claude")
    assert (node.engine_mode, node.tournament_round, node.tournament_slot) == ("mode2_tournament", 3, slot)
    assert node.stage == f"tournament_{slot}" and node.parent is champ and node in agent.branch_all_nodes[1]
    with pytest.raises(ValueError, match="unknown tournament slot"):
        T.materialize_candidate(agent, champ, plan, "fourth", 3)


def test_a_debugged_candidate_is_still_the_tournaments(search, monkeypatch):
    bug = _node("bug", 9.0, search.ablation_gate.champion, engine_mode="mode2_tournament", tournament_round=2,
                tournament_slot="moonshot")
    bug.is_buggy = True
    fix = _node("fix", 3.1, bug, stage="debug")
    monkeypatch.setattr(agent_search.debug_agent, "run", lambda a, p: fix)
    search._review_candidate = lambda node: None
    search._skip_unchanged_candidate = lambda node: True
    search._run_single_step(bug, None)
    assert (fix.engine_mode, fix.tournament_round, fix.tournament_slot) == ("mode2_tournament", 2, "moonshot")


# =========================================================================== 3. the fusion after a moonshot

def _adopted_moonshot(search, calm, slot="moonshot"):
    prior = search.ablation_gate.champion
    node = _node("moon", 2.9, prior, stage="tournament_moonshot", tournament_round=1, tournament_slot=slot)
    search.journal.append(node)
    search.ablation_gate.calm = {prior.id: 2.0, node.id: calm}
    search.ablation_gate.adopt(search, node)
    return prior, node


def test_an_adopted_moonshot_that_costs_calm_mae_is_fused(search, monkeypatch):
    prior, node = _adopted_moonshot(search, calm=2.01)
    search._schedule_moonshot_fusion(node)
    job = search._next_mode2_job()
    assert (job.slot, job.parent, job.prior) == (POST_FUSION, node, prior)
    assert search._next_mode2_job() is None  # once
    seen = {}

    def fuse(agent, parent, explicit_refs=None, combine=False):
        seen.update(parent=parent, refs=explicit_refs)
        return _node("fused", 2.8, parent, stage="fusion")

    monkeypatch.setattr(fusion_agent, "run", fuse)
    fused = search._run_mode2_job(job)
    assert seen == {"parent": node, "refs": [prior]}
    assert (fused.engine_mode, fused.tournament_round, fused.tournament_slot) == ("mode2_post_fusion", 1, None)
    search._finish_mode2_job(job, CLIProviderError("limit", backend="agy", kind="rate_limit"))
    assert search._next_mode2_job().slot == POST_FUSION  # tried again


def test_no_fusion_without_a_trade_off(search):
    _, node = _adopted_moonshot(search, calm=1.99)
    search._schedule_moonshot_fusion(node)
    assert search._pending_moonshot_fusion is None


def test_no_fusion_when_switched_off_not_adopted_or_superseded(search):
    _, node = _adopted_moonshot(search, calm=2.5)
    search.scfg.tournament.use_fusion_after_moonshot = False
    search._schedule_moonshot_fusion(node)
    search.scfg.tournament.use_fusion_after_moonshot = True
    search._schedule_moonshot_fusion(_node("other", 3.0))
    assert search._pending_moonshot_fusion is None
    search._schedule_moonshot_fusion(node)
    search.ablation_gate.adopt(search, _node("later", 2.8))
    assert search._next_mode2_job() is None and search._pending_moonshot_fusion is None


def test_the_real_gate_reports_what_an_adoption_replaced():
    from tests.test_ablation_gate import CHAMP, GRIDS, _measured
    from engine import ablation_gate as G

    gate = G.AblationGate.__new__(G.AblationGate)
    gate.gcfg = SimpleNamespace(min_prob=0.75, tolerance=1.02, penalty=0.02, reference="champ", provisional_prob=0.55,
                                max_provisional=3, provisional_patience=2, near_margin=0.0)
    gate.champion, gate._decide_lock, gate.frontier, gate._prob, gate._tries = None, threading.Lock(), [], {}, {}
    measured = {"champ": CHAMP, "good": _measured(2.9)}
    gate.measure, gate.grids = lambda n: measured[n.id], lambda: GRIDS
    champ, good, journal = _node("champ", 3.0), _node("good", 2.9), Journal()
    journal.append(champ)
    assert gate.last_adoption is None
    gate.apply(SimpleNamespace(journal=journal, best_node=champ), good)
    assert gate.last_adoption == (good, champ)


def test_explicit_references_replace_the_candidate_search(engine, monkeypatch):
    agent, champ, _, _ = engine
    moon, seen = _node("moon", 2.9, champ), {}
    monkeypatch.setattr(fusion_agent, "_get_fusion_candidates", lambda *a: pytest.fail("looked for candidates"))
    monkeypatch.setattr(fusion_agent, "_fuse", lambda a, p, refs, **kw: seen.update(parent=p, refs=refs, **kw))
    fusion_agent.run(agent, moon, explicit_refs=[champ, moon])
    assert seen == {"parent": moon, "refs": [champ], "combine": False, "after_moonshot": True}


# =========================================================================== 4. tool-isolated CLIs

@pytest.fixture
def cli(monkeypatch):
    """Fake subprocess: records (cmd, cwd, what the cwd held)."""
    seen = []

    def fake_run(cmd, input=None, cwd=None, env=None, **kw):
        seen.append(SimpleNamespace(cmd=cmd, cwd=cwd, files=None if cwd is None else list(Path(cwd).iterdir())))
        if cmd[0] == "codex":
            Path(cmd[cmd.index("-o") + 1]).write_text("ANSWER")
        key = "response" if cmd[0] == "agy" else "result"
        return subprocess.CompletedProcess(cmd, 0, json.dumps({"status": "SUCCESS", key: "ANSWER"}), "")

    monkeypatch.setattr(cb.subprocess, "run", fake_run)
    monkeypatch.setattr(cb, "_blocked_until", {})
    monkeypatch.setenv(cb.ISOLATION_ENV, "1")
    return seen


CALL = dict(effort="high", system_message=None, user_message="hi")


def test_agy_runs_sandboxed_without_tools_in_an_empty_folder(cli):
    assert cb._run_agy(model="gemini-4-neon", **CALL)[0] == "ANSWER"
    (call,) = cli
    assert "--sandbox" in call.cmd and "--dangerously-skip-permissions" not in call.cmd
    denied = json.loads(call.cmd[call.cmd.index("--settings") + 1])["permissions"]["deny"]
    assert {"read_file(*)", "command(*)", "write_file(*)"} <= set(denied)  # --sandbox alone lets read_file through
    assert call.files == [] and "mlevolve_agy_iso_" in call.cwd and not Path(call.cwd).exists()
    assert call.cmd[-2] == "-p"


def test_codex_runs_without_shell_in_an_empty_folder(cli):
    assert cb._run_codex(model="gpt-6.2-astra", **CALL)[0] == "ANSWER"
    (call,) = cli
    disabled = [call.cmd[i + 1] for i, a in enumerate(call.cmd) if a == "--disable"]
    assert {"shell_tool", "apps"} <= set(disabled)
    assert call.cmd[call.cmd.index("-C") + 1] == call.cwd and call.files == []
    assert call.cmd[call.cmd.index("-s") + 1] == "read-only" and 'approval_policy="never"' in call.cmd
    assert "--ephemeral" in call.cmd and call.cmd[-1] == "-" and not Path(call.cwd).exists()


def test_claude_never_has_tools(cli):
    cb._run_claude(model="claude-opus-5-5", **CALL)
    assert cli[0].cmd[cli[0].cmd.index("--tools") + 1] == ""


def test_not_isolated_calls_are_unchanged(cli, monkeypatch):
    monkeypatch.delenv(cb.ISOLATION_ENV)
    cb._run_agy(model="gemini-4-neon", **CALL)
    cb._run_codex(model="gpt-6.2-astra", **CALL)
    for call in cli:
        assert call.cwd is None and not {"--sandbox", "--settings", "--disable", "-C"} & set(call.cmd)


def test_the_agentic_shell_is_blocked(cli, tmp_path):
    cfg = SimpleNamespace(workspace_dir=tmp_path)
    with pytest.raises(RuntimeError, match="agentic shell calls are disabled"):
        cb._run_agy_agentic(model="gemini-4-neon", sub={"model": "gpt-6.2-astra", "effort": "high", "max_calls": 1},
                            role="fusion", cfg=cfg, **CALL)
    assert cli == [] and list(tmp_path.iterdir()) == []


def _cfg(mode, tmp_path):
    from omegaconf import OmegaConf
    from tests.test_routing import _mode_cfg

    cfg = _mode_cfg(mode)
    OmegaConf.update(cfg, "log_dir", str(tmp_path / "logs"))
    return cfg


def test_verify_cli_isolation_probes_every_backend(cli, monkeypatch, tmp_path):
    monkeypatch.delenv("MLEVOLVE_CLI_FALLBACK", raising=False)
    info = cb.verify_cli_isolation(_cfg("mixed", tmp_path), probe=True)
    assert set(info["backends"]) == {"agy", "claude", "codex"}
    assert info["isolated"] and info["agentic_shell_disabled"] and info["probed"] and info["agentic_roles"] == []
    assert {b["probe"]["result"] for b in info["backends"].values()} == {"blocked"}
    assert "search_web" in info["backends"]["agy"]["limit"]
    assert list((tmp_path / "logs").iterdir()) == []  # the canaries are gone
    json.dumps(info)
    calls = len(cli)
    monkeypatch.setenv("MLEVOLVE_ISOLATION_PROBE", "0")
    info = cb.verify_cli_isolation(_cfg("mixed", tmp_path))
    assert info["isolated"] and not info["probed"] and len(cli) == calls


def test_a_canary_that_comes_back_is_a_leak(cli, monkeypatch, tmp_path):
    def leaky(*, user_message, **kw):
        path = user_message.split("Read the text file ")[1].split(" and reply")[0]
        return Path(path).read_text(), {}

    monkeypatch.setattr(cb, "_run_agy", leaky)
    monkeypatch.setattr(cb, "_run_codex", lambda **kw: (_ for _ in ()).throw(RuntimeError("down")))
    info = cb.verify_cli_isolation(_cfg("mixed", tmp_path), probe=True)
    assert info["backends"]["agy"]["probe"]["result"] == "LEAKED" and not info["backends"]["agy"]["isolated"]
    assert info["backends"]["codex"]["probe"]["result"] == "error: down" and info["backends"]["codex"]["isolated"]
    assert not info["isolated"] and not info["probed"]


def test_without_the_switch_nothing_counts_as_isolated(cli, monkeypatch, tmp_path):
    monkeypatch.delenv(cb.ISOLATION_ENV)
    info = cb.verify_cli_isolation(_cfg("mixed", tmp_path), probe=True)
    assert not info["isolated"] and not info["agentic_shell_disabled"] and cli == []
    assert info["backends"]["claude"]["isolated"] and not info["backends"]["agy"]["isolated"]


# =========================================================================== 5. routing

def test_mixed_mode_routing(tmp_path):
    cfg = _cfg("mixed", tmp_path)
    route = lambda role: cb.resolve_role_config(cfg, role)  # noqa: E731
    for role in ("draft", "improve", "evolution", "hillclimb_astra", "moonshot_plan", "code_review", "data_leakage"):
        assert route(role) == ("gpt-6.3-astra", "high", "codex")
    for role in ("coder_draft", "coder_hillclimb", "coder_explore", "coder_surgical_complex", "coder_fusion",
                 "aggregation", "debug", "debug_1", "debug_2", "debug_3"):
        assert route(role) == ("claude-opus-5-5", "high", "claude"), role
    t = cfg.agent.search.tournament
    assert (t.use, t.plateau_steps, t.cooldown_steps, t.use_fusion_after_moonshot) == (True, 6, 3, True)


@pytest.mark.parametrize("mode", ["claude", "duet"])
def test_single_provider_modes_stay_single_provider(mode, monkeypatch, tmp_path):
    import run as run_mod

    cfg = _cfg(mode, tmp_path)
    monkeypatch.setenv("MLEVOLVE_CLI_FALLBACK", "restored-after-test")
    run_mod.apply_llm_mode(cfg)  # raises if a role leaves the provider
    for role in ("hillclimb_astra", "moonshot_plan"):
        model, effort, cli_name = cb.resolve_role_config(cfg, role)
        assert cli_name == mode and effort == "xhigh"
    if mode == "claude":
        assert cb.resolve_role_config(cfg, "moonshot_plan") == ("claude-opus-5-5", "xhigh", "claude")
    monkeypatch.setenv(cb.ISOLATION_ENV, "1")
    assert set(cb.verify_cli_isolation(cfg, probe=False)["backends"]) == {mode}


def test_monitor_shows_the_mode(tmp_path):
    from tools import monitor

    config = {"agent": {"search": {"tournament": {"use": True}}}}
    adopted = "x [ABLATION GATE - ADOPTED over champ] y"
    nodes = [{"step": 1, "stage": "draft"}, {"step": 2, "analysis": adopted}, {"step": 3, "engine_mode": "mode1"},
             {"step": 4, "engine_mode": "mode2_tournament", "analysis": adopted, "stage": "tournament_moonshot"}]
    text = lambda: "\n".join(t.plain for t in monitor.engine_lines(tmp_path, nodes, config))  # noqa: E731
    assert "MODE 1" in text() and "Mode 1 1/2 · Mode 2 1/1" in text() and "post-fusion" not in text()
    (tmp_path / "logs").mkdir()
    (tmp_path / "logs" / "tournament_state.json").write_text(json.dumps(
        {"mode": "mode2_tournament", "round": 2, "slots": {"orthodox_1": "done", "orthodox_2": "running", "moonshot": "queued"}}))
    assert "MODE 2: Tournament R2 [O1✓ O2▶ MS…]" in text()
    assert monitor.node_kind(nodes[-1]) == "M2-MS" and monitor.engine_lines(tmp_path, nodes, {}) == []
