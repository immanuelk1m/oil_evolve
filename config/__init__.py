"""Configuration and setup utils (CLI-only, 11-role models, step-based budget)."""

from dataclasses import dataclass, field
import datetime
import json
import logging
from pathlib import Path
from typing import Hashable, cast

import coolname
import shutup
from omegaconf import OmegaConf


from utils import copytree, preproc_data, serialize

shutup.mute_warnings()
logger = logging.getLogger("MLEvolve")


@dataclass
class WorkersConfig:
    """Idea workers whose proposals the role's lead model synthesizes (see llm.cli_backend.generate)."""
    model: str
    effort: str = "medium"
    n: int = 3


@dataclass
class SubConfig:
    """GPT sub-model a Neon lead may call agentically via ./ask_sub (see llm.cli_backend._run_agy_agentic)."""
    model: str
    effort: str = "medium"
    max_calls: int = 3


@dataclass
class RoleModelConfig:
    model: str
    effort: str = "medium"
    cli: str | None = None
    workers: WorkersConfig | None = None
    sub: SubConfig | None = None


@dataclass
class ModelsConfig:
    """One model per role; values come from config.yaml (agent.models)."""
    draft: RoleModelConfig
    planner: RoleModelConfig
    evolution: RoleModelConfig
    fusion: RoleModelConfig
    aggregation: RoleModelConfig
    coder: RoleModelConfig
    improve: RoleModelConfig
    debug: RoleModelConfig
    code_review: RoleModelConfig
    data_leakage: RoleModelConfig
    result_parse: RoleModelConfig
    # routing-table roles (optional: a missing role falls back to `coder` in resolve_role_config)
    coder_draft: RoleModelConfig | None = None
    coder_hillclimb: RoleModelConfig | None = None
    coder_explore: RoleModelConfig | None = None
    coder_surgical: RoleModelConfig | None = None
    coder_surgical_complex: RoleModelConfig | None = None
    coder_light: RoleModelConfig | None = None
    coder_light_short: RoleModelConfig | None = None
    coder_fusion: RoleModelConfig | None = None
    aggregation_plan: RoleModelConfig | None = None
    debug_1: RoleModelConfig | None = None
    debug_2: RoleModelConfig | None = None
    debug_3: RoleModelConfig | None = None
    # Mode 2 (agents/tournament_agent.py): specification-only breakthrough roles, wrapped by `planner`
    hillclimb_astra: RoleModelConfig | None = None
    moonshot_plan: RoleModelConfig | None = None


@dataclass
class DecayConfig:
    exploration_constant: float
    lower_bound: float
    alpha: float
    phase_ratios: list


@dataclass
class AnchorConfig:
    """Search anchored on the champion (engine/node_selection.select_anchored): for runs that start from a mature
    seed, where a from-scratch branch cannot catch up within the step budget."""
    use: bool = False
    frontier_prob: float = 0.85       # share of steps that expand the champion or a provisional node directly
    champion_min_prob: float = 0.3    # of those, the champion's share while provisional nodes exist
    dead_branch_nodes: int = 8        # a branch this large with no feasible node is closed
    dead_branch_margin: float = 0.10  # so is a branch whose best Full MAE trails the champion by more than this
    reward_margin: float = 0.05       # infeasible nodes further behind earn no credit for beating their parent


@dataclass
class TournamentConfig:
    """Mode 2 (engine/agent_search.py): when the steady search stalls, three candidates on the champion in parallel
    (two orthodox, one moonshot), then back to Mode 1."""
    use: bool = True
    plateau_steps: int = 6                  # steps without an adoption or a stronger provisional node before a round
    cooldown_steps: int = 3                 # Mode 1 steps after a round without an adoption before the next one
    use_fusion_after_moonshot: bool = True  # fuse an adopted moonshot that costs Calm MAE with the champion it beat


@dataclass
class SearchConfig:
    max_debug_depth: int
    num_drafts: int
    metric_improvement_threshold: float
    back_debug_depth: int
    num_bugs: int
    num_improves: int
    topk_max_improves: int
    max_improve_failure: int
    parallel_search_num: int
    branch_stagnation_threshold: int
    topk_stagnation_threshold: int
    top_candidates_size: int
    stagnation_window: int
    explore_switch_start: float
    explore_switch_end: float
    min_exploration_weight: float
    topk_early_k: int
    topk_early_max_per_branch: int
    topk_late_k: int
    topk_late_max_per_branch: int
    force_backprop_late_threshold: float
    force_backprop_late_prob: float
    force_backprop_mid_threshold: float
    force_backprop_mid_modulo: int
    recent_best_window: int
    fusion_min_step_ratio: float
    fusion_max_step_ratio: float
    fusion_min_successful_nodes: int
    fusion_min_branches: int
    use_stagnation_detection: bool = True
    anchor: AnchorConfig = field(default_factory=AnchorConfig)
    # escalation: after this many steps with no adoption and no stronger provisional node, part of the steps on
    # the champion's branch use a larger coordinated change (plan mode hillclimb) or combine near-misses
    escalate_after: int = 20
    escalate_hillclimb_prob: float = 0.5
    escalate_combine_prob: float = 0.25
    tournament: TournamentConfig = field(default_factory=TournamentConfig)


@dataclass
class AblationGateConfig:
    """When a node that beats the champion may replace it (engine/ablation_gate.py)."""
    use: bool = False
    min_prob: float = 0.75    # P(better than the champion) required on the adoption window
    tolerance: float = 1.02   # the other four metrics: at most this multiple of the reference node's
    penalty: float = 0.02     # an unclear node's search score = champion's score + penalty
    reference: str = "fair_base"  # node id; "" or unknown = the champion in legacy mode
    # provisional candidates (not adopted, yet better): the frontier the search builds on
    provisional_prob: float | None = 0.55  # P(better) required; None = no provisional tier
    max_provisional: int = 3
    provisional_patience: int = 6          # children without a step up before a provisional node is retired
    near_margin: float = 0.03              # feasible nodes this close behind the champion get a P(better) note
    min_window_prob: float = 0.55
    max_rank_degradation: float = 0.50
    max_window_rank_gap: float = 1.00
    remove_tolerance: float = 1.005
    complexity_prob_per_param: float = 0.02
    complexity_prob_per_branch: float = 0.01
    jackknife_drop_k: int = 2
    nested_hpo_probe_trials: int = 12


@dataclass
class AgentConfig:
    steps: int
    initial_drafts: int
    seed: int
    models: ModelsConfig
    check_data_leakage: bool
    fusion_vs_evolution_prob: float
    branch_fusion_trigger_prob: float
    max_fusion_drafts: int
    use_global_memory: bool
    memory_similarity_threshold: float
    memory_embedding_device: str
    memory_embedding_model_path: str
    search: SearchConfig
    decay: DecayConfig
    use_diff_mode: bool = True
    use_stepwise_generation: bool = False
    use_evolution: bool = True
    use_fusion: bool = True
    use_aggregation: bool = True
    leakage_audit_on_new_best: bool = True
    leakage_max_threshold: float = 0.999
    leakage_min_ratio: float = 0.75   # audit a node whose MAE is below this share of the seed's
    ablation_gate: AblationGateConfig = field(default_factory=AblationGateConfig)


@dataclass
class ExecConfig:
    timeout: int
    agent_file_name: str


@dataclass
class ColdstartConfig:
    use_coldstart: bool
    task_json_path: str
    model_json_path: str
    description: str


@dataclass
class InitSolutionConfig:
    use: bool = False
    path: str = ""
    node_id: str | None = None  # fixed id for the seed node (e.g. the ablation gate's reference)


@dataclass
class PipelineConfig:
    """Settings for sealed validation, evolution and evaluation."""
    fair_val52_only: bool = True        # Stage 0 cuts the run's input at the evaluation boundary
    validation_mode: str = "nested_val260"
    lineage_audit: bool = True         # Verify the adopted lineage before HPO
    require_hpo_contract: bool = True   # the validator enforces PARAMS + HPO_SPACE
    auto_run_post_stages: bool = True   # run the stages after evolution at all (False: evolution only)
    auto_hpo: bool = True               # Stage 2
    auto_eval: bool = True              # Stage 3 (opens the sealed evaluation, once per run)
    update_leaderboard: bool = True     # Stage 4
    leaderboard_path: str = "/home/t-lab01/myoil/harf/out/harf_hpo/leaderboard.csv"
    myoil_out_dir: str = "/home/t-lab01/myoil/harf/out"  # baseline predictions
    hpo_trials: int = 100
    hpo_max_attempts: int = 200
    hpo_seed: int = 0
    hpo_slots: int = 2
    eval_causal_spot_check: bool = True
    resume_run: str | None = None       # runs/<exp_name> to continue in place (alias: resume_run)


@dataclass
class Config(Hashable):
    data_dir: Path
    desc_file: Path | None

    goal: str | None
    eval: str | None

    log_dir: Path
    log_level: str
    workspace_dir: Path

    preprocess_data: bool
    copy_data: bool

    exp_name: str
    exp_id: str

    torch_hub_dir: str
    pretrain_model_dir: str

    exec: ExecConfig
    agent: AgentConfig
    cpu_number: str

    coldstart: ColdstartConfig

    init_solution: InitSolutionConfig = field(default_factory=InitSolutionConfig)
    pipeline: PipelineConfig = field(default_factory=PipelineConfig)
    # the full data set: cut to the validation split in Stage 0
    source_data_dir: Path | None = None
    # a new run that continues a prior run's tree (agent.steps = additional steps)
    resume_from: str | None = None
    # the same run, continued in place from the stage it stopped at
    resume_run: str | None = None
    # node id -> solution file: added on resume as a new branch and made the champion (skipped once in the journal)
    resume_seeds: dict[str, str] = field(default_factory=dict)
    # LLM routing mode: "mixed" = agent.models in config.yaml; other names load config/modes/<name>.yaml
    llm_mode: str = "mixed"
    # Provider fallback chain for llm.cli_backend (MLEVOLVE_CLI_FALLBACK); None = keep the default chain
    cli_fallback: str | None = None


PIPELINE_STATE = "pipeline_state.json"  # in a run's root folder; written by pipeline.py


def run_root(cfg) -> Path:
    """The run's own folder: runs/<exp_name>, holding logs/, workspace/, splits/, hpo/ and eval/."""
    return Path(cfg.log_dir).parent


def _load_cfg(
    path: Path = Path(__file__).parent / "config.yaml", use_cli_args: bool = True
) -> Config:
    cfg = OmegaConf.load(path)
    cli = OmegaConf.from_cli() if use_cli_args else OmegaConf.create()
    resume_run = cli.get("resume_run") or OmegaConf.select(cli, "pipeline.resume_run")
    if resume_run:  # the run's own command line, overridden by the new one
        root = Path(str(resume_run))
        state = root / PIPELINE_STATE
        saved = json.loads(state.read_text(encoding="utf-8")).get("cli", []) if state.is_file() else []
        cli = OmegaConf.merge(OmegaConf.from_dotlist(saved), cli)
        if (OmegaConf.select(cli, "pipeline.validation_mode") is None
                and (root / "splits" / "val52" / "manifest.json").is_file()
                and not (root / "splits" / "val260" / "manifest.json").is_file()):
            OmegaConf.update(cli, "pipeline.validation_mode", "val52")
        cli.resume_run = str(Path(str(resume_run)).resolve())
    mode = str(cli.get("llm_mode") or cfg.get("llm_mode") or "mixed")
    if mode != "mixed":
        overlay_path = Path(path).parent / "modes" / f"{mode}.yaml"
        if not overlay_path.is_file():
            raise ValueError(f"Unknown llm_mode={mode!r}: {overlay_path} not found")
        overlay = OmegaConf.load(overlay_path)
        models = OmegaConf.select(overlay, "agent.models")
        if models is not None:  # replace wholesale so no base `sub:` / `workers:` survives
            OmegaConf.update(cfg, "agent.models", models, merge=False)
            del overlay.agent["models"]
        cfg = OmegaConf.merge(cfg, overlay)
        cfg.llm_mode = mode
    return OmegaConf.merge(cfg, cli)


def load_cfg(path: Path = Path(__file__).parent / "config.yaml") -> Config:
    """Load config from .yaml file and CLI args, and set up logging directory."""
    return prep_cfg(_load_cfg(path))


def prep_cfg(cfg: Config) -> Config:
    repo_root = Path(__file__).parent.parent.resolve()
    if cfg.data_dir is None:
        raise ValueError("`data_dir` must be provided.")

    if cfg.desc_file is None and cfg.goal is None:
        raise ValueError(
            "You must provide either `goal=...` or `desc_file=...`."
        )

    data_dir_path = Path(str(cfg.data_dir))
    if not data_dir_path.is_absolute():
        data_dir_path = (repo_root / data_dir_path).resolve()
    cfg.data_dir = data_dir_path

    if cfg.get("source_data_dir") is None:
        cfg.source_data_dir = cfg.data_dir
    cfg.source_data_dir = (repo_root / str(cfg.source_data_dir)).resolve()

    if cfg.desc_file is not None:
        desc_path = Path(str(cfg.desc_file))
        if not desc_path.is_absolute():
            desc_path = (repo_root / desc_path).resolve()
        cfg.desc_file = desc_path

    if getattr(cfg, "init_solution", None) and getattr(cfg.init_solution, "path", ""):
        init_path = Path(str(cfg.init_solution.path))
        if not init_path.is_absolute():
            cfg.init_solution.path = str((repo_root / init_path).resolve())

    top_log_dir = Path(cfg.log_dir).resolve()
    top_workspace_dir = Path(cfg.workspace_dir).resolve()
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    cfg.exp_name = f"{timestamp}_{cfg.exp_name or coolname.generate_slug(3)}"

    cfg.resume_run = cfg.get("resume_run") or OmegaConf.select(cfg, "pipeline.resume_run")
    if cfg.resume_run:
        per_run_root = Path(str(cfg.resume_run)).resolve()
        if not per_run_root.is_dir():
            raise ValueError(f"resume_run={cfg.resume_run}: no such run")
        cfg.exp_name = per_run_root.name
        cfg.log_dir, cfg.workspace_dir = per_run_root / "logs", per_run_root / "workspace"
    elif top_log_dir == top_workspace_dir:
        runs_root = top_log_dir
        runs_root.mkdir(parents=True, exist_ok=True)
        per_run_root = (runs_root / cfg.exp_name).resolve()
        cfg.log_dir = (per_run_root / "logs").resolve()
        cfg.workspace_dir = (per_run_root / "workspace").resolve()
    else:
        top_log_dir.mkdir(parents=True, exist_ok=True)
        top_workspace_dir.mkdir(parents=True, exist_ok=True)
        cfg.log_dir = (top_log_dir / cfg.exp_name).resolve()
        cfg.workspace_dir = (top_workspace_dir / cfg.exp_name).resolve()

    cfg_schema: Config = OmegaConf.structured(Config)
    cfg = OmegaConf.merge(cfg_schema, cfg)
    if cfg.pipeline.validation_mode not in ("nested_val260", "val52"):
        raise ValueError("pipeline.validation_mode must be nested_val260 or val52")
    return cast(Config, cfg)


def _config_for_output(cfg: Config):
    return OmegaConf.create(OmegaConf.to_container(cfg, resolve=False))


def load_task_desc(cfg: Config):
    """Load task description from markdown file or config str."""
    if cfg.desc_file is not None:
        if not (cfg.goal is None and cfg.eval is None):
            logger.warning(
                "Ignoring goal and eval args because task description file is provided."
            )
        with open(cfg.desc_file, encoding="utf-8") as f:
            return f.read()

    if cfg.goal is None:
        raise ValueError(
            "`goal` (and optionally `eval`) must be provided if a task description file is not provided."
        )

    task_desc = {"Task goal": cfg.goal}
    if cfg.eval is not None:
        task_desc["Task evaluation"] = cfg.eval
    return task_desc


def prep_agent_workspace(cfg: Config) -> None:
    """Setup the agent's workspace and link/copy input data."""
    (cfg.workspace_dir / "input").mkdir(parents=True, exist_ok=True)
    (cfg.workspace_dir / "working").mkdir(parents=True, exist_ok=True)
    (cfg.workspace_dir / "submission").mkdir(parents=True, exist_ok=True)

    if cfg.pipeline.fair_val52_only:
        from engine.splits import INPUT_FILES, verify_sealed_workspace  # engine imports config: import lazily
        for name in INPUT_FILES:
            link = cfg.workspace_dir / "input" / name
            if not link.exists():
                link.symlink_to(Path(cfg.data_dir).resolve() / name)
        logger.info("[seal] workspace input: %s", verify_sealed_workspace(cfg.workspace_dir / "input"))
        return
    if cfg.resume_run and any((cfg.workspace_dir / "input").iterdir()):
        return  # continued in place: its input is already there
    copytree(cfg.data_dir, cfg.workspace_dir / "input", use_symlinks=not cfg.copy_data)
    if cfg.preprocess_data:
        preproc_data(cfg.workspace_dir / "input")


def save_run(cfg: Config, journal, *, best_node=None) -> None:
    from engine.search_node import filter_journal  # engine imports config: import lazily
    cfg.log_dir.mkdir(parents=True, exist_ok=True)

    filtered_journal = filter_journal(journal)
    serialize.dump_json(journal, cfg.log_dir / "journal.json")
    serialize.dump_json(filtered_journal, cfg.log_dir / "filtered_journal.json")
    OmegaConf.save(config=_config_for_output(cfg), f=cfg.log_dir / "config.yaml")

    if best_node is None:
        best_node = journal.get_best_node()
    if best_node is not None:
        with open(cfg.log_dir / "best_solution.py", "w", encoding="utf-8") as f:
            f.write(best_node.code)
