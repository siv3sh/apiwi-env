"""Load JSONL task files."""

from __future__ import annotations

import json
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

MODEL_VISIBLE_FIELDS = {"id", "archetype", "instruction", "workflow_graph", "contamination_note"}

EVAL_TASK_IDS = {
    "t009",
    "t010",
    "t019",
    "t020",
    "t029",
    "t030",
    "t039",
    "t040",
    "t049",
    "t050",
}


def load_tasks(split: str = "eval") -> list[dict]:
    """Load tasks from train or eval split."""
    if split not in ("train", "eval"):
        raise ValueError(f"Invalid split: {split}. Must be 'train' or 'eval'.")
    path = DATA_DIR / f"{split}.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"Task file not found: {path}. Run scripts/generate_tasks.py first.")
    tasks: list[dict] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                task = json.loads(line)
                if task.get("split", split) != split:
                    raise ValueError(
                        f"Task {task.get('id')} has split={task.get('split')!r}, "
                        f"expected {split!r}. Regenerate with scripts/generate_tasks.py."
                    )
                tasks.append(task)
    return tasks


def strip_ground_truth(task: dict) -> dict:
    """Return task dict safe for model context — no ground_truth or reward_tiers."""
    return {k: v for k, v in task.items() if k in MODEL_VISIBLE_FIELDS}
