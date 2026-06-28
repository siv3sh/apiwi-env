"""Verifiers-compatible environment entry point."""

from __future__ import annotations

import os

from apiwi_env.harness import APIWIHarness
from apiwi_env.reward import compute_reward
from apiwi_env.tasks.loader import load_tasks
from apiwi_env.verifier import APIWIVerifier


def load_environment(split: str = "eval") -> dict:
    """
    Returns the environment dict in verifiers format.
    split: "train" | "eval"
    """
    verifier_key = os.environ.get("APIWI_VERIFIER_KEY", "apiwi-verifier-secret-local")
    verifier = APIWIVerifier(verifier_api_key=verifier_key)
    return {
        "name": "apiwi-env",
        "version": "0.1.0",
        "split": split,
        "tasks": load_tasks(split),
        "harness": APIWIHarness(verifier=verifier),
        "verifier": verifier,
        "reward_fn": compute_reward,
    }
