"""The fair end-to-end pipeline, one command:

    .venv/bin/python pipeline.py exp_name=harf_fair_v1 [config overrides...]
    .venv/bin/python pipeline.py resume_run=runs/<exp_name>     # continue from the stage it stopped at

  0 split        cut the data at the first evaluation origin and build the validation bundle
  1 evolution    the architecture search (run.py)
  1.5 lineage_audit  verify the adopted lineage for nested validation runs
  2 hpo          Optuna TPE on val52 of the chosen solution's PARAMS / HPO_SPACE (hpo/auto_hpo.py)
  3 sealed_eval  open the evaluation period once for the frozen solution + parameters (hpo/sealed_eval.py)
  4 leaderboard  add the result to the 14-variable leaderboard

Everything lands in runs/<exp_name>/: splits/, logs/, workspace/, hpo/, eval/ and pipeline_state.json.
"""

from __future__ import annotations

import datetime
import json
import logging
import os
import sys
from contextlib import contextmanager
from pathlib import Path

from config import PIPELINE_STATE, load_cfg, run_root

logger = logging.getLogger("MLEvolve")

STAGES = ("split", "evolution", "lineage_audit", "hpo", "sealed_eval", "leaderboard")


class State:
    """runs/<exp_name>/pipeline_state.json: which stage the run is in and which ones are done."""

    def __init__(self, root: Path):
        self.path = root / PIPELINE_STATE
        self.data = {"stage": None, "stages": {}, "cli": [], "target_steps": None, "error": None}
        if self.path.is_file():
            self.data |= json.loads(self.path.read_text(encoding="utf-8"))

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.data, indent=2), encoding="utf-8")
        os.replace(tmp, self.path)

    def done(self, stage: str) -> bool:
        return self.data["stages"].get(stage, {}).get("status") == "done"

    def mark(self, stage: str, status: str, error: str | None = None) -> None:
        now = datetime.datetime.now().isoformat(timespec="seconds")
        entry = self.data["stages"].setdefault(stage, {})
        entry["status"] = status
        entry["started" if status == "running" else "finished"] = now
        self.data["stage"], self.data["error"] = stage, error
        self.save()

    @contextmanager
    def stage(self, name: str):
        self.mark(name, "running")
        logger.info("[pipeline] stage %s", name)
        try:
            yield
        except BaseException as exc:
            status = "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed"
            self.mark(name, status, f"{type(exc).__name__}: {exc}")
            raise
        self.mark(name, "done")

    def finish(self) -> None:
        self.data["stage"] = "done"
        self.save()


def _sealed_bundle(source: Path, out: Path, build) -> dict:
    """Build a bundle once and verify its inputs on subsequent stages and resumes."""
    from engine.splits import INPUT_FILES, MANIFEST, sha256, verify_sealed_workspace

    path = out / MANIFEST
    if path.is_file():
        manifest = json.loads(path.read_text(encoding="utf-8"))
        if any(sha256(Path(source) / name) != manifest[f"source_{Path(name).stem}_sha256"]
               for name in INPUT_FILES):
            raise RuntimeError(f"{out}: the source data changed since this run started")
    else:
        manifest = build(source, out)
    verified = verify_sealed_workspace(out)
    if any(manifest[key] != value for key, value in verified.items()):
        raise RuntimeError(f"{out}: the validation bundle differs from its manifest")
    return manifest


def split_and_seal(cfg) -> dict:
    """Stage 0: build the configured validation data and point evolution at it."""
    from engine.splits import MANIFEST, build_val260_bundle, build_val52_bundle

    splits = run_root(cfg) / "splits"
    mode = cfg.pipeline.validation_mode
    if mode == "nested_val260":
        out, build = splits / "val260", build_val260_bundle
    elif mode == "val52":
        out, build = splits / "val52", build_val52_bundle
    else:
        raise ValueError("pipeline.validation_mode must be nested_val260 or val52")
    if getattr(cfg, "resume_run", None):
        if (splits / "val260" / MANIFEST).is_file():
            existing = "nested_val260"
        elif (splits / "val52" / MANIFEST).is_file():
            existing = "val52"
        else:
            existing = mode
        if existing != mode:
            raise ValueError(f"{run_root(cfg)}: its validation split differs from {mode}")
    manifest = _sealed_bundle(cfg.source_data_dir, out, build)
    cfg.data_dir = out
    return manifest


def record_cli_isolation(cfg) -> dict:
    """Check that no language model of the search can read local files (the sealed data among them) and save the
    result to logs/cli_isolation.json, which the fairness audit reports. `from_step`: the search steps made before
    the first recorded check, so a run that started without one is not reported as isolated throughout."""
    from llm.cli_backend import verify_cli_isolation
    from run import apply_llm_mode, prior_steps

    apply_llm_mode(cfg)  # the provider fallback chain decides which backends can be called
    info = verify_cli_isolation(cfg)
    if leaked := [b for b, v in info["backends"].items() if (v["probe"] or {}).get("result") == "LEAKED"]:
        raise RuntimeError(f"CLI isolation does not hold: {', '.join(leaked)} read a local test file, so the search "
                           "could read the sealed evaluation data")
    path = Path(cfg.log_dir) / "cli_isolation.json"
    from_step = 0
    for earlier in filter(None, (run_root(cfg), cfg.resume_from)):
        if steps := prior_steps(earlier):
            saved = Path(earlier) / "logs" / "cli_isolation.json"
            before = json.loads(saved.read_text(encoding="utf-8")) if saved.is_file() else {}
            from_step = max(from_step, before.get("from_step", 0) if before.get("isolated") else steps)
    info["from_step"] = from_step
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(info, indent=2), encoding="utf-8")
    os.replace(tmp, path)
    print("[pipeline] CLI isolation: " + ", ".join(
        f"{b} {'isolated' if v['isolated'] else 'NOT isolated'} ({(v['probe'] or {}).get('result', 'not probed')})"
        for b, v in info["backends"].items()), flush=True)
    return info


def _checked(cfg) -> None:
    """Refuse a configuration the later stages cannot finish, before the search spends a step on it."""
    p, root = cfg.pipeline, run_root(cfg)
    if Path(cfg.log_dir) != root / "logs" or Path(cfg.workspace_dir) != root / "workspace":
        raise ValueError("the pipeline needs log_dir == workspace_dir (one folder per run)")
    if p.fair_val52_only and cfg.preprocess_data:
        raise ValueError("pipeline.fair_val52_only links the cut data into the workspace: set preprocess_data=False")
    if p.auto_run_post_stages and not p.fair_val52_only and (p.auto_hpo or p.auto_eval):
        raise ValueError("the sealed stages need pipeline.fair_val52_only=True: a search that saw the evaluation "
                         "period cannot be evaluated on it (set pipeline.auto_run_post_stages=False)")
    if p.fair_val52_only and (subs := [r for r, rc in cfg.agent.models.items() if rc is not None and rc.get("sub")]):
        raise ValueError(f"pipeline.fair_val52_only blocks the agentic shell: remove `sub:` from {', '.join(subs)}")
    if p.auto_run_post_stages and p.auto_hpo and not p.require_hpo_contract:
        raise ValueError("pipeline.auto_hpo needs pipeline.require_hpo_contract=True")


def run_pipeline(cfg) -> Path:
    """Run every stage that is not done yet; returns the run's folder."""
    from run import prior_steps, run_evolution

    _checked(cfg)
    p, root = cfg.pipeline, run_root(cfg)
    state = State(root)
    cli = [a for a in sys.argv[1:] if "=" in a and a.split("=")[0] not in ("resume_run", "pipeline.resume_run")]
    if cfg.resume_run and state.data["target_steps"] is not None:
        if any(a.startswith("agent.steps=") for a in cli):  # a new total for this run
            state.data["target_steps"] = int(cfg.agent.steps)
        cfg.agent.steps = state.data["target_steps"]
    else:
        state.data["cli"] = cli
        prior = prior_steps(cfg.resume_from) if cfg.resume_from else 0
        state.data["target_steps"] = prior + int(cfg.agent.steps)

    if p.fair_val52_only:
        os.environ["MLEVOLVE_ISOLATED_CLI"] = "1"  # llm/cli_backend.py: no model gets tools or local files
        with state.stage("split"):
            split_and_seal(cfg)
        if not state.done("evolution"):
            record_cli_isolation(cfg)

    if not state.done("evolution"):
        with state.stage("evolution"):
            run_evolution(cfg)
    if p.auto_run_post_stages and p.auto_hpo:
        if p.lineage_audit and p.validation_mode == "nested_val260" and not state.done("lineage_audit"):
            with state.stage("lineage_audit"):
                from engine.ablation_gate import audit_champion_lineage
                audit_champion_lineage(root, cfg)
        if not state.done("hpo"):
            with state.stage("hpo"):
                from hpo import auto_hpo
                if p.validation_mode == "nested_val260":
                    from engine.splits import build_val52_bundle
                    _sealed_bundle(cfg.source_data_dir, root / "splits" / "val52", build_val52_bundle)
                auto_hpo.run_all(root, cfg)
        if p.auto_eval:
            from hpo import sealed_eval
            if not state.done("sealed_eval"):
                with state.stage("sealed_eval"):
                    sealed_eval.run_all(root, cfg)
            if p.update_leaderboard and not state.done("leaderboard"):
                with state.stage("leaderboard"):
                    sealed_eval.publish(root, cfg)
    state.finish()
    return root


if __name__ == "__main__":
    run_pipeline(load_cfg())
