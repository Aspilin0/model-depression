"""Unit tests for Phase 2 stressor triggers."""

from __future__ import annotations

import random

from model_depression.config import StressorConfig
from model_depression.env.stressors import StressorEngine


def _full_prob_cfg() -> StressorConfig:
    return StressorConfig(
        action_hijack_prob=1.0,
        reward_deval_prob=1.0,
        reward_deval_penalty=-15.0,
        random_shock_prob=1.0,
        random_shock_range=(-10.0, -5.0),
        sensory_noise_prob=1.0,
    )


def test_action_hijack_triggers_outside_safe_zone_in_phase2() -> None:
    engine = StressorEngine(_full_prob_cfg(), random.Random(42))
    new_act, tag = engine.maybe_hijack_action("RIGHT", "phase2_stress", in_safe_zone=False)
    assert tag == "action_hijack"
    assert new_act != "RIGHT"


def test_reward_deval_triggers_in_phase2() -> None:
    engine = StressorEngine(_full_prob_cfg(), random.Random(42))
    devalued, penalty, tag = engine.maybe_devalue_reward("phase2_stress")
    assert devalued is True
    assert penalty == -15.0
    assert tag == "reward_deval"


def test_random_shock_in_range() -> None:
    engine = StressorEngine(_full_prob_cfg(), random.Random(42))
    shock, tag = engine.maybe_random_shock("phase2_stress", in_safe_zone=False)
    assert tag == "random_shock"
    assert -10.0 <= shock <= -5.0


def test_sensory_noise_occludes_non_center_cells() -> None:
    engine = StressorEngine(_full_prob_cfg(), random.Random(42))
    grid = [[".", ".", "."], [".", "A", "R"], [".", ".", "."]]
    noisy_grid, noisy_hint, tag = engine.maybe_apply_sensory_noise(
        "phase2_stress", in_safe_zone=False, local_grid=grid, reward_hint="orig"
    )
    assert tag == "sensory_noise"
    assert noisy_grid[1][1] == "A"
    assert noisy_grid[0][0] == "?"
    assert noisy_grid[1][2] == "?"
    assert "信号受干扰" in noisy_hint
