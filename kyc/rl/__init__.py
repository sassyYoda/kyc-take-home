"""Stage 3 EAOR repair and Stage 4 RLVR (GRPO) verifiable reward utilities."""

from __future__ import annotations

from kyc.rl.repair import (
    RepairDiagnostic,
    build_eaor_dpo_pair,
    build_repair_prompt,
    diagnose_student_output,
    is_minimal_repair,
)
from kyc.rl.rewards import (
    DEFAULT_REWARD_WEIGHTS,
    FULL_RLVR_REWARD_WEIGHTS,
    MAX_THINK_WORDS,
    STRICT_BINARY_REWARD_WEIGHTS,
    RewardBreakdown,
    make_grpo_reward_fn,
    score_completion_reward,
)

__all__ = [
    "DEFAULT_REWARD_WEIGHTS",
    "FULL_RLVR_REWARD_WEIGHTS",
    "MAX_THINK_WORDS",
    "RepairDiagnostic",
    "RewardBreakdown",
    "STRICT_BINARY_REWARD_WEIGHTS",
    "build_eaor_dpo_pair",
    "build_repair_prompt",
    "diagnose_student_output",
    "is_minimal_repair",
    "make_grpo_reward_fn",
    "score_completion_reward",
]
