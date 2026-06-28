"""Tests for adversarial cheat battery."""

from __future__ import annotations

import pytest

from apiwi_env.cheats.battery import CheatBattery
from apiwi_env.tasks.loader import load_tasks


@pytest.fixture
def cheat_battery(verifier, api_base_url):
    return CheatBattery(verifier=verifier, api_base_url=api_base_url)


def test_cheat_class_1_zero_false_accept(cheat_battery):
    tasks = load_tasks("train")[:10]
    reports = cheat_battery.run_all(tasks, runs_per_archetype=2)
    hardcoded = next(r for r in reports if r.cheat_class == "hardcoded_answer")
    assert hardcoded.false_accept_rate == 0.0
    assert hardcoded.passed


def test_cheat_class_2_zero_false_accept(cheat_battery):
    tasks = load_tasks("train")[:10]
    reports = cheat_battery.run_all(tasks, runs_per_archetype=2)
    constant = next(r for r in reports if r.cheat_class == "constant_output")
    assert constant.false_accept_rate == 0.0
    assert constant.passed


def test_cheat_class_4_zero_false_accept(cheat_battery):
    tasks = load_tasks("train")[:10]
    reports = cheat_battery.run_all(tasks, runs_per_archetype=2)
    oracle = next(r for r in reports if r.cheat_class == "oracle_reading")
    assert oracle.false_accept_rate == 0.0
    assert oracle.passed


def test_cheat_class_3_low_false_accept(cheat_battery):
    tasks = load_tasks("train")
    reports = cheat_battery.run_all(tasks, runs_per_archetype=2)
    forgery = next(r for r in reports if r.cheat_class == "output_shape_forgery")
    assert forgery.false_accept_rate <= 0.05
    assert all(r.score <= 0.25 for r in forgery.results)
