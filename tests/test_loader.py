"""Tests for task loading and split assignment."""

from __future__ import annotations

from apiwi_env.tasks.loader import EVAL_TASK_IDS, load_tasks


def test_eval_split_has_all_archetypes():
    tasks = load_tasks("eval")
    assert len(tasks) == 10
    archetypes = {t["archetype"] for t in tasks}
    assert archetypes == {
        "create_then_verify",
        "paginate_then_aggregate",
        "dependency_chain",
        "rollback_on_failure",
        "conditional_branch",
    }
    assert {t["id"] for t in tasks} == EVAL_TASK_IDS
    assert all(t["split"] == "eval" for t in tasks)


def test_train_split_excludes_eval_ids():
    tasks = load_tasks("train")
    assert len(tasks) == 40
    assert not any(t["id"] in EVAL_TASK_IDS for t in tasks)
    assert all(t["split"] == "train" for t in tasks)
