import ast
import json
import os
import shutil
import time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from agents.draft_agent import plan_initial_draft
from agents import draft_agent
from engine.agent_search import AgentSearch as Agent
from engine.executor import Interpreter, submission_file
from engine.search_node import Journal
from omegaconf import OmegaConf
from rich.status import Status
from config import load_task_desc, prep_agent_workspace, run_root, save_run, load_cfg
from engine import baseline_val52, solution_manager
from engine.splits import MANIFEST
from harf_runtime import constants as C
from utils.serialize import load_json
from utils.visualization import journal_to_string_tree
from utils.seed import set_global_seed
from engine.coldstart import build_guidance_description
from utils.logging_config import setup_logging
from llm import duet_mailbox, is_provider_error, probe_blocked, provider_unblock_at, recent_blocks

PROVIDER_BACKOFF_BASE = 30.0   # seconds; doubles per consecutive provider failure
PROVIDER_BACKOFF_MAX = 900.0
BLOCKED_POLL = 30.0            # seconds between looks at a blocked provider while every step is deferred
THROTTLE_BLOCKS = 2            # this many usage-limit blocks within THROTTLE_WINDOW halve the parallel steps
THROTTLE_WINDOW = 1800.0
SINGLE_PROVIDER_MODES = ("claude", "duet")  # llm_mode name = the only CLI backend its roles may use


def _role_routes(cfg) -> dict:
    from llm import resolve_role_config
    return {role: resolve_role_config(cfg, role) for role, rc in cfg.agent.models.items() if rc is not None}


def apply_llm_mode(cfg) -> None:
    """Export the mode's provider fallback chain and check a single-provider mode really is one."""
    if cfg.get("cli_fallback") is not None:
        os.environ["MLEVOLVE_CLI_FALLBACK"] = str(cfg.cli_fallback)
    if cfg.llm_mode in SINGLE_PROVIDER_MODES:
        only = cfg.llm_mode
        bad = [f"{role}={m} ({cli})" for role, (m, _, cli) in _role_routes(cfg).items() if cli != only]
        bad += [f"{role} has sub/workers" for role, rc in cfg.agent.models.items()
                if rc is not None and (rc.get("sub") or rc.get("workers"))]
        if bad:
            raise ValueError(f"llm_mode={only} but non-{only.capitalize()} routes: " + ", ".join(bad))


def run():
    """The whole fair pipeline (pipeline.py): the search, then HPO, sealed evaluation and leaderboard."""
    from pipeline import run_pipeline

    run_pipeline(load_cfg())


def run_evolution(cfg) -> None:
    """Stage 1: the architecture search on cfg.data_dir."""
    workspace_record = os.environ.pop("MLEVOLVE_WORKSPACE_RECORD", None)
    apply_llm_mode(cfg)
    if cfg.torch_hub_dir:
        import torch  # only for the hub cache; candidates import torch in their own processes

        torch.hub.set_dir(cfg.torch_hub_dir)
    set_global_seed(cfg.agent.seed)
    logger = setup_logging(cfg)
    logger.info(f'Starting run "{cfg.exp_name}"')
    logger.info("[mode] %s: %s", cfg.llm_mode, " ".join(
        f"{role}={m}/{e}" for role, (m, e, _) in _role_routes(cfg).items()))

    task_desc = load_task_desc(cfg)

    if cfg.coldstart.use_coldstart:
        logger.info("Loading guidance from knowledge base")
        cfg.coldstart.description = build_guidance_description(cfg)
        logger.info(f"Guidance description: {cfg.coldstart.description}")

    with Status("Preparing agent workspace (copying and extracting files) ..."):
        prep_agent_workspace(cfg)
    if workspace_record:
        Path(workspace_record).write_text(f"{cfg.workspace_dir}\n", encoding="utf-8")

    resume_dir = Path(str(cfg.resume_from)).resolve() if cfg.get("resume_from") else None
    if cfg.resume_run and (prior := prior_steps(run_root(cfg))):
        resume_dir = run_root(cfg)  # this run, continued in place: cfg.agent.steps is its total
        check_fair_resume(cfg, resume_dir)
        cfg.agent.steps = max(0, cfg.agent.steps - prior)
    elif resume_dir:
        check_fair_resume(cfg, resume_dir)
        copy_resume_workspace(resume_dir, cfg.workspace_dir, logger)

    journal = Journal()
    agent = Agent(
        task_desc=task_desc,
        cfg=cfg,
        journal=journal,
    )
    if resume_dir:
        resume_agent(agent, cfg, resume_dir, logger)
        restore_baseline(agent, cfg, resume_dir, logger)

    interpreter = Interpreter(
        cfg.workspace_dir, **OmegaConf.to_container(cfg.exec), cfg=cfg  # type: ignore
    )
    if agent.ablation_gate is not None:
        agent.ablation_gate.probe_slot = interpreter.probe_slot

    status = Status("[green]Generating code...")

    def exec_callback(*args, **kwargs):
        status.update("[magenta]Executing code...")
        res = interpreter.run(*args, **kwargs)
        status.update("[green]Generating code...")
        return res

    def step_task(node=None):
        if node:
            logger.info(f"[step_task] Processing node: {node.id}")
        else:
            logger.info("[step_task] Processing virtual root node.")
        return agent.step(exec_callback=exec_callback, node=node)

    max_workers = interpreter.max_parallel_run
    total_steps = cfg.agent.steps
    initial_draft_count = 0 if resume_dir else min(cfg.agent.initial_drafts, cfg.agent.search.num_drafts, total_steps)
    logger.info("Execution workers: %d. Initial drafts: %d.", max_workers, initial_draft_count)

    executor = ThreadPoolExecutor(max_workers=max_workers)
    draft_workers = ThreadPoolExecutor(max_workers=max(1, initial_draft_count))
    interrupted = False
    try:
        pending = set()
        initial_results = add_resume_seeds(agent, cfg, exec_callback, logger) if resume_dir else []
        completed = len(agent.journal) - 1
        if initial_draft_count > 0:
            agent.update_data_preview()
            completed, initial_results = run_initial_drafts(
                agent, cfg, initial_draft_count, draft_workers, executor,
                exec_callback, pending, logger, expand=step_task, max_workers=max_workers,
            )

        slots = min(max_workers, total_steps - completed) - len(pending)
        for slot in range(slots):
            node = initial_results[slot] if slot < len(initial_results) else None
            pending.add(executor.submit(step_task, node))

        search_loop(agent, cfg, executor, step_task, pending, completed, total_steps, max_workers, logger)
    except KeyboardInterrupt:
        interrupted = True
        logger.info("KeyboardInterrupt received, terminating subprocesses")
        duet_mailbox.stop_waiting()
        interpreter.terminate_all_subprocesses()
        if agent.ablation_gate is not None:
            agent.ablation_gate.stop_probes()
        raise
    finally:
        draft_workers.shutdown(wait=not interrupted, cancel_futures=interrupted)
        executor.shutdown(wait=not interrupted, cancel_futures=interrupted)



RESUME_WORKSPACE_DIRS = ("submission", "best_solution", "best_submission", "top_solution", "global_memory")


def copy_resume_workspace(resume_dir: Path, workspace_dir: Path, logger) -> None:
    """Carry prior submissions / best / top-K / memory into the new run's workspace."""
    for name in RESUME_WORKSPACE_DIRS:
        src = resume_dir / "workspace" / name
        if src.is_dir():
            shutil.copytree(src, Path(workspace_dir) / name, dirs_exist_ok=True)
    logger.info("[resume] copied prior workspace artifacts from %s", resume_dir)


def prior_steps(run_dir) -> int:
    """Steps a run's saved journal holds (0 when there is none yet)."""
    path = Path(run_dir) / "logs" / "journal.json"
    return len(load_json(path, Journal)) - 1 if path.is_file() else 0


def check_fair_resume(cfg, resume_dir: Path) -> None:
    """Only a fair run on the same split may be continued: any other tree was selected on the evaluation period."""
    if not cfg.pipeline.fair_val52_only:
        return
    splits = resume_dir / "splits"
    split = "val260" if (splits / "val260" / MANIFEST).is_file() else "val52"
    manifest = splits / split / MANIFEST
    if baseline_val52.load(resume_dir / "logs") is None or not manifest.is_file():
        raise ValueError(f"resume_from={resume_dir}: not a fair {split} run (no logs/{baseline_val52.FILE} or "
                         f"splits/{split} manifest)")
    if json.loads(manifest.read_text()) != json.loads((Path(cfg.data_dir) / MANIFEST).read_text()):
        raise ValueError(f"resume_from={resume_dir}: its validation split differs from this run's")


def restore_baseline(agent, cfg, resume_dir: Path, logger) -> None:
    """The resumed run's seed metrics stay the baseline. A legacy (non-fair) run has none recorded: its baseline is
    the official one of the evaluation period it searched on."""
    logs = resume_dir / "logs"
    saved = baseline_val52.load(logs)
    if saved is None and not cfg.pipeline.fair_val52_only:
        saved = ("official baseline", dict(C.EVAL168_LEGACY_BASELINE))
    if saved is not None:
        path = baseline_val52.load_submission_path(logs)
        if path is None and (workspace := getattr(cfg, "workspace_dir", None)) is not None:
            copied = submission_file(workspace, saved[0])
            if copied.is_file():
                path = copied.resolve()
        agent.baseline_submission_path = path
        agent.baseline_metrics = baseline_val52.save(cfg.log_dir, *saved, submission_path=path)
        logger.info("[resume] baseline %s: Full MAE %.6f", saved[0], agent.baseline_metrics["mae_all"])


def resume_agent(agent, cfg, resume_dir: Path, logger) -> None:
    """Load a prior run's journal and rebuild the search state derived from it.

    `agent.steps` becomes the number of ADDITIONAL steps; the total is prior + additional
    so step-progress gates (fusion window, late backprop) continue from where the run stopped.
    """
    journal = load_json(resume_dir / "logs" / "journal.json", Journal)
    root = journal.nodes[0]
    if root.stage != "root":
        raise ValueError(f"{resume_dir}: journal.nodes[0] is not the virtual root")
    agent.journal = journal
    agent.virtual_root = root

    for n in journal.nodes:
        n.lock = False                               # selection locks are per-process
        n.expected_child_count = len(n.children)     # drop children that were in flight at shutdown

    for n in journal.nodes[1:]:
        bid = n.branch_id
        if bid is not None:
            agent.branch_all_nodes.setdefault(bid, []).append(n)
            agent.branch_successful_nodes.setdefault(bid, [])
            agent.branch_node_count[bid] = agent.branch_node_count.get(bid, 0) + 1
            if not n.execution_skipped and n.is_buggy is False and n.metric is not None and n.metric.value is not None:
                agent.branch_successful_nodes[bid].append(n)
        if n.feasible and not n.is_duplicate and n.is_valid and n.is_buggy is False:
            solution_manager.update_top_candidates(agent, n)
    branch_ids = [b for b in agent.branch_all_nodes]
    agent.next_branch_id = max(branch_ids, default=0) + 1
    agent.seen_code_hashes = {n.code_hash for n in journal.nodes if n.code_hash}
    agent.seen_pred_hashes = {n.pred_hash for n in journal.nodes if n.pred_hash}
    agent.fusion_draft_count = sum(1 for n in journal.nodes if n.stage == "fusion_draft")
    agent.best_node = journal.get_best_node()
    if getattr(getattr(agent, "ablation_gate", None), "is_nested", False) and agent.best_node is not None:
        path = resume_dir / "workspace" / "best_solution" / "node_id.txt"
        if path.is_file():
            saved_id = path.read_text(encoding="utf-8").strip()
            best_score = agent.best_node.metric.value
            agent.best_node = next((n for n in journal.feasible_nodes
                                    if n.id == saved_id and n.metric.value == best_score),
                                   agent.best_node)

    prior = len(journal) - 1
    cfg.agent.steps = prior + int(cfg.agent.steps)
    agent.current_step = prior
    best = agent.best_node
    logger.info(
        "[resume] %s: %d prior nodes, %d branches, best=%s (%s); running to step %d",
        resume_dir, prior, len(branch_ids), best.metric.value if best else None,
        best.id if best else None, cfg.agent.steps,
    )


def add_resume_seeds(agent, cfg, exec_callback, logger) -> list:
    """Run each new `resume_seeds` solution as its own branch and make it the champion. Returns the new nodes."""
    added = []
    known = {n.id for n in agent.journal.nodes}
    for node_id, path in (cfg.get("resume_seeds") or {}).items():
        if node_id in known:
            logger.info("[resume] seed %s is already in the journal", node_id)
            continue
        path = Path(__file__).resolve().parent / path
        path.read_text(encoding="utf-8")  # a missing file must fail here, not fall back to an LLM draft
        node = draft_agent.run(agent, init_solution_path=str(path), node_id=node_id)
        node.plan = _seed_plan(path)
        node.pending_execution = True
        agent.execute_deferred_node(node, exec_callback)
        if node.is_buggy or not node.feasible or node.is_duplicate:
            raise RuntimeError(f"resume seed {node_id} is not a feasible new solution: {node.analysis}")
        if agent.ablation_gate is not None:
            agent.ablation_gate.install_champion(agent, node)
        save_progress(agent, cfg)
        added.append(node)
    if not added and agent.ablation_gate is not None and agent.best_node is not None:
        agent.ablation_gate.install_champion(agent, agent.best_node)
        if getattr(agent.ablation_gate, "is_nested", False):
            save_progress(agent, cfg)  # persist rejudged champion/frontier before new work starts
    return added


def search_loop(agent, cfg, executor, step_task, pending, completed, total_steps, max_workers, logger):
    """Main search loop.

    Provider (LLM CLI) failures are counted apart from other step failures and are NOT
    resubmitted immediately: they wait for a shared, exponentially growing cooldown (or the
    earliest provider reset when every backend is blocked) so a quota outage cannot spin
    the search loop with zero new nodes.
    """
    journal = agent.journal
    provider_failures = other_failures = consecutive_provider = deferred = 0
    resume_at = 0.0
    owed = []          # steps to start as soon as a slot is free (fewer slots while throttled)
    throttled = False
    while completed < total_steps and (pending or deferred or owed):
        if not pending:  # everything deferred: sleep until the cooldown ends, looking at the provider meanwhile
            time.sleep(min(BLOCKED_POLL, max(0.0, resume_at - time.time())))
        if probe_blocked():  # a blocked provider answers again: do not wait for its stated reset time
            resume_at, consecutive_provider = time.time(), 0
        done, pending = wait(pending, return_when=FIRST_COMPLETED, timeout=1.0)
        next_nodes = []
        for future in done:
            try:
                node = future.result()
            except Exception as exc:
                if is_provider_error(exc):
                    provider_failures += 1
                    consecutive_provider += 1
                    deferred += 1
                    backoff = min(PROVIDER_BACKOFF_MAX, PROVIDER_BACKOFF_BASE * 2 ** (consecutive_provider - 1))
                    resume_at = max(resume_at, time.time() + backoff, provider_unblock_at())
                    logger.warning(
                        "Search step failed: LLM provider error (consecutive=%d); resubmit deferred %.0fs: %s",
                        consecutive_provider, resume_at - time.time(), exc,
                    )
                else:
                    other_failures += 1
                    logger.exception("Search step failed")
                    next_nodes.append(None)
                continue
            consecutive_provider = 0
            if node is None:
                logger.info("No available search node")
            else:
                next_nodes.append(node)

        if deferred and time.time() >= resume_at:
            next_nodes.extend([None] * deferred)
            deferred = 0

        owed.extend(next_nodes)
        if throttled != (recent_blocks(THROTTLE_WINDOW) >= THROTTLE_BLOCKS):
            throttled = not throttled
            logger.warning("Parallel steps %s: %d usage-limit block(s) in the last %.0f min",
                           f"halved to {max(1, max_workers // 2)}" if throttled else f"back to {max_workers}",
                           recent_blocks(THROTTLE_WINDOW), THROTTLE_WINDOW / 60)
        workers = max(1, max_workers // 2) if throttled else max_workers
        if done or next_nodes or (owed and len(pending) < workers):
            completed = save_progress(agent, cfg)
            capacity = max(0, min(workers, total_steps - completed) - len(pending))
            for node in owed[:capacity]:
                pending.add(executor.submit(step_task, node))
            owed = owed[capacity:]
            buggy_nodes = sum(1 for n in journal.nodes if n.is_buggy)
            logger.info(
                "Progress: %d/%d steps completed, %d tasks running | provider_failures=%d "
                "(consecutive=%d, deferred=%d) other_step_failures=%d buggy_nodes=%d",
                completed, total_steps, len(pending), provider_failures,
                consecutive_provider, deferred, other_failures, buggy_nodes,
            )
            if completed == total_steps:
                logger.info(journal_to_string_tree(journal))
    return {"provider_failures": provider_failures, "other_failures": other_failures}


def save_progress(agent, cfg) -> int:
    """Write the journal; returns (and records on the agent) the number of completed steps."""
    with agent.journal_lock:
        if getattr(getattr(agent, "ablation_gate", None), "is_nested", False):
            save_run(cfg, agent.journal, best_node=agent.best_node)
        else:
            save_run(cfg, agent.journal)
        agent.current_step = len(agent.journal) - 1
        return agent.current_step


def _seed_plan(init_path) -> str:
    """Describe the seed from its own module docstring (never hard-coded hyperparameters)."""
    try:
        doc = ast.get_docstring(ast.parse(Path(init_path).read_text(encoding="utf-8"))) or ""
    except (OSError, SyntaxError, ValueError):
        doc = ""
    name = Path(init_path).name
    return f"Seed solution {name}: {doc.strip()[:1500]}" if doc.strip() else f"Seed solution {name} (verified baseline)."


def run_initial_drafts(agent, cfg, count, draft_workers, executor, exec_callback, executions, logger,
                       expand=None, max_workers=0):
    """Schedule seed init_solution (if enabled) plus diverse LLM drafts into the execution pool."""
    plans = []
    coding = {}
    completed = 0
    results = []
    remaining_llm_drafts = count

    init_cfg = getattr(cfg, "init_solution", None)
    if getattr(init_cfg, "use", False) and remaining_llm_drafts > 0:
        init_path = getattr(init_cfg, "path", "")
        if not init_path or not Path(init_path).is_file():
            raise RuntimeError(f"Configured seed baseline file is missing: {init_path!r}")
        seed_node = draft_agent.run(agent, init_solution_path=init_path, node_id=getattr(init_cfg, "node_id", None))
        seed_node.pending_execution = True
        seed_node.lock = True
        plans.append(_seed_plan(init_path))
        seed_run = executor.submit(agent.execute_deferred_node, seed_node, exec_callback)
        executions.add(seed_run)
        logger.info("Seed baseline draft submitted for execution: node %s (%s)", seed_node.id, init_path)
        remaining_llm_drafts -= 1
        try:
            seed_result = seed_run.result()
        except Exception as exc:
            raise RuntimeError(f"Seed {seed_node.id} failed before baseline registration") from exc
        if seed_result.is_buggy or agent.baseline_metrics is None:
            raise RuntimeError(f"Seed {seed_node.id} did not produce a valid baseline")

    def plan_next(index: int):
        """Plan draft `index` (seeing every plan so far, for diversity), or None once all are planned."""
        return draft_workers.submit(plan_initial_draft, agent, tuple(plans)) if index <= remaining_llm_drafts else None

    next_index = 1
    planning = plan_next(next_index)

    while planning is not None or coding or (remaining_llm_drafts == 0 and executions):
        active = set(coding) | executions
        if planning is not None:
            active.add(planning)
        if not active:
            break
        done, _ = wait(active, return_when=FIRST_COMPLETED, timeout=1.0)

        if planning in done:
            done.remove(planning)
            try:
                plan, prompt = planning.result()
            except Exception:
                logger.exception("Initial draft %d planning failed", next_index)
            else:
                plans.append(plan)
                coding[draft_workers.submit(agent.prepare_initial_draft, plan, prompt)] = next_index
                logger.info("Initial draft %d plan ready, code generation submitted", next_index)

            next_index += 1
            planning = plan_next(next_index)

        for future in done:
            if future in coding:
                index = coding.pop(future)
                try:
                    node, prompt = future.result()
                except Exception:
                    logger.exception("Initial draft %d code generation or review failed", index)
                    continue
                agent.register_initial_draft(node, prompt)
                executions.add(executor.submit(agent.execute_deferred_node, node, exec_callback))
                logger.info("Initial draft %d code reviewed, execution submitted for node %s", index, node.id)
            elif future in executions:
                executions.remove(future)
                try:
                    node = future.result()
                except Exception:
                    logger.exception("Initial-phase task failed")
                else:
                    # Early expansion: a finished node (e.g. the seed) starts searching on an idle
                    # worker instead of idling until the remaining drafts are planned and coded.
                    # Root is never expanded here: root selection could add drafts beyond the plan.
                    drafts_in_flight = planning is not None or bool(coding)
                    if (expand is not None and drafts_in_flight and node is not None
                            and node is not agent.virtual_root and len(executions) < max_workers):
                        executions.add(executor.submit(expand, node))
                        logger.info("Early expansion of node %s while initial drafts are still in flight", node.id)
                    else:
                        results.append(node)
                completed = save_progress(agent, cfg)
        if planning is None and not coding and len(results) >= count:
            break

    agent.current_step = completed
    return completed, results


if __name__ == "__main__":
    run()
