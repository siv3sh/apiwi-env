"""Graded reward function for APIWI tasks."""

from __future__ import annotations

from apiwi_env.verifier import APIWIVerifier


def compute_reward(task: dict, session_id: str, verifier: APIWIVerifier) -> float:
    """
    Graded reward 0.0 to 1.0.
    Tiers defined per task in reward_tiers field.
    Partial credit for partial completion.
    Never binary — always graded.
    """
    score = verifier.verify(task, session_id)
    return max(0.0, min(1.0, score))
