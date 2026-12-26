"""Stdlib-only shared benchmark constants for BlindSpec evaluation and shard merging."""

from __future__ import annotations

ALL_CONDITIONS: tuple[str, ...] = ("C1", "C2", "C3", "C4_c1", "C4_unit", "C4_prop")
CONDITION_ALIASES: dict[str, str] = {"C4": "C4_prop"}
CONDITION_LABELS: dict[str, str] = {
    "C1": "C1_code_aware",
    "C2": "C2_blind_unit",
    "C3": "C3_blind_unit_property",
    "C4_c1": "C4_c1_code_aware_spec_ambiguity_filter",
    "C4_unit": "C4_unit_c2_spec_ambiguity_filter",
    "C4_prop": "C4_prop_c3_spec_ambiguity_filter",
}
C4_PARENT: dict[str, str] = {"C4_c1": "C1", "C4_unit": "C2", "C4_prop": "C3"}
C4_CONDITIONS: tuple[str, ...] = tuple(C4_PARENT.keys())

LANGUAGE_ORDER: tuple[str, ...] = ("python", "typescript")

SUMMARY_COLUMNS: list[str] = [
    "condition",
    "mode",
    "model",
    "n_tasks",
    "n_evaluated",
    "f2p_rate",
    "p2f_rate",
    "precision",
    "avg_runtime_s",
    "total_prompt_tokens",
    "total_completion_tokens",
    "avg_estimated_prompt_tokens",
    "avg_token_cost_usd",
    "total_token_cost_usd",
    "schema_valid_rate",
    "leak_check_pass_rate",
]
