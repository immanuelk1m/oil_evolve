"""MLEvolve CLI-only LLM interface (zero external API SDK dependencies)."""

from .cli_backend import (
    CLIProviderError,
    CLIRateLimitError,
    generate,
    is_provider_error,
    probe_blocked,
    provider_unblock_at,
    recent_blocks,
    query,
    resolve_cli,
    resolve_role_config,
)
from .types import (
    FunctionCallType,
    FunctionSpec,
    OutputType,
    PromptType,
    compile_prompt_to_md,
    extract_json_object,
    normalize_schema_for_codex,
)

__all__ = [
    "CLIProviderError",
    "CLIRateLimitError",
    "is_provider_error",
    "probe_blocked",
    "provider_unblock_at",
    "recent_blocks",
    "FunctionCallType",
    "FunctionSpec",
    "OutputType",
    "PromptType",
    "compile_prompt_to_md",
    "extract_json_object",
    "generate",
    "normalize_schema_for_codex",
    "query",
    "resolve_cli",
    "resolve_role_config",
]
