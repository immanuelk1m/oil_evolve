"""Configuration and setup utils (CLI-only, 11-role models, step-based budget)."""

from dataclasses import dataclass, field
import datetime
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
class RoleModelConfig:
    model: str
    effort: str = "medium"
    cli: str | None = None
    workers: WorkersConfig | None = None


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


@dataclass
class DecayConfig:
    exploration_constant: float
    lower_bound: float
    alpha: float
    phase_ratios: list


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
    leakage_min_threshold: float = 3.90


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
    resume_from: str | None = None


def _load_cfg(
    path: Path = Path(__file__).parent / "config.yaml", use_cli_args: bool = True
) -> Config:
    cfg = OmegaConf.load(path)
    if use_cli_args:
        cfg = OmegaConf.merge(cfg, OmegaConf.from_cli())
    return cfg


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

    if top_log_dir == top_workspace_dir:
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

    copytree(cfg.data_dir, cfg.workspace_dir / "input", use_symlinks=not cfg.copy_data)
    if cfg.preprocess_data:
        preproc_data(cfg.workspace_dir / "input")


def save_run(cfg: Config, journal) -> None:
    from engine.search_node import filter_journal  # engine imports config: import lazily
    cfg.log_dir.mkdir(parents=True, exist_ok=True)

    filtered_journal = filter_journal(journal)
    serialize.dump_json(journal, cfg.log_dir / "journal.json")
    serialize.dump_json(filtered_journal, cfg.log_dir / "filtered_journal.json")
    OmegaConf.save(config=_config_for_output(cfg), f=cfg.log_dir / "config.yaml")

    best_node = journal.get_best_node()
    if best_node is not None:
        with open(cfg.log_dir / "best_solution.py", "w", encoding="utf-8") as f:
            f.write(best_node.code)
