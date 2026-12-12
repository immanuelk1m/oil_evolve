"""Local deterministic validation package (zero HTTP grading server)."""

from engine.validation.harf_validator import (
    check_harf_architecture_compliance,
    compute_normalized_code_hash,
    format_harf_metrics_summary,
    validate_harf_submission,
)
from engine.validation.hpo_contract import extract_hpo_contract, make_probe_values, render_with_params

__all__ = [
    "check_harf_architecture_compliance",
    "compute_normalized_code_hash",
    "extract_hpo_contract",
    "format_harf_metrics_summary",
    "make_probe_values",
    "render_with_params",
    "validate_harf_submission",
]
