"""Task registry with train/eval splits."""

from __future__ import annotations

from apiwi_env.tasks.loader import load_tasks, strip_ground_truth


class TaskRegistry:
    """Registry of tasks indexed by ID with split management."""

    def __init__(self, split: str = "eval") -> None:
        self.split = split
        self._tasks = load_tasks(split)
        self._by_id = {t["id"]: t for t in self._tasks}

    @property
    def tasks(self) -> list[dict]:
        return list(self._tasks)

    @property
    def task_ids(self) -> list[str]:
        return list(self._by_id.keys())

    def get(self, task_id: str) -> dict | None:
        return self._by_id.get(task_id)

    def get_model_task(self, task_id: str) -> dict | None:
        task = self.get(task_id)
        if task is None:
            return None
        return strip_ground_truth(task)

    def filter_by_archetype(self, archetype: str) -> list[dict]:
        return [t for t in self._tasks if t["archetype"] == archetype]

    def __len__(self) -> int:
        return len(self._tasks)


def get_registry(split: str = "eval") -> TaskRegistry:
    return TaskRegistry(split=split)
