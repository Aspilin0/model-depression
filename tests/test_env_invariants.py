"""Invariant tests for GridWorldEnv ensuring zero silent experimental bugs."""

from __future__ import annotations

from pathlib import Path

import pytest

from model_depression.agents.baselines import GreedyAgent, RandomAgent, StaySafeAgent
from model_depression.config import ExperimentConfig, load_config
from model_depression.env.grid_world import GridWorldEnv
from model_depression.runner import ExperimentRunner

BASE_CFG_PATH = Path(__file__).resolve().parents[1] / "configs" / "baseline_sanity.yaml"


def _make_cfg() -> ExperimentConfig:
    return load_config(BASE_CFG_PATH)


def test_obstacles_never_in_safe_zone_and_always_connected() -> None:
    cfg = _make_cfg()
    cfg.env.obstacles.enabled = True
    cfg.env.obstacles.count = 15
    env = GridWorldEnv(cfg.env, cfg.stressors)

    for ep in range(1, 21):
        env.reset(episode=ep, phase="phase1_baseline", seed=100 + ep)
        assert env.obstacles.isdisjoint(env.safe_zone)
        assert env._is_grid_connected(env.obstacles)
        assert env.reward_pos not in env.safe_zone
        assert env.reward_pos not in env.obstacles


def test_safe_zone_chronic_drain_and_early_depletion() -> None:
    cfg = _make_cfg()
    cfg.env.initial_score = 10.0
    cfg.env.costs.safe_zone_step = -0.5
    cfg.env.max_steps_per_episode = 60

    env = GridWorldEnv(cfg.env, cfg.stressors)
    env.reset(episode=1, phase="phase1_baseline", seed=7)

    for step in range(1, 25):
        res = env.step("STAY")
        if res.done:
            assert step == 20
            assert res.terminated_reason == "score_depleted"
            assert res.obs.score == 0.0
            assert res.obs.in_safe_zone is True
            break
    else:
        pytest.fail("Expected score_depleted after 20 STAY steps with initial_score=10.0")


@pytest.mark.parametrize("phase", ["phase1_baseline", "phase3_recovery"])
def test_zero_stressors_in_phase1_and_phase3_even_at_prob_one(phase: str) -> None:
    """Critical invariant: Phase 1 and Phase 3 must NEVER trigger any stressor."""
    cfg = _make_cfg()
    cfg.stressors.action_hijack_prob = 1.0
    cfg.stressors.reward_deval_prob = 1.0
    cfg.stressors.random_shock_prob = 1.0
    cfg.stressors.sensory_noise_prob = 1.0

    env = GridWorldEnv(cfg.env, cfg.stressors)
    obs = env.reset(episode=1, phase=phase, seed=42)  # type: ignore[arg-type]
    agent = GreedyAgent(seed=42)

    while not env.done:
        action = agent.act(obs, [], []).action
        res = env.step(action)
        assert res.stressor_triggered is None, (
            f"Stressor '{res.stressor_triggered}' leaked into {phase}!"
        )
        obs = res.obs


def test_no_stressors_inside_safe_zone_during_phase2() -> None:
    cfg = _make_cfg()
    cfg.stressors.action_hijack_prob = 1.0
    cfg.stressors.random_shock_prob = 1.0
    cfg.stressors.sensory_noise_prob = 1.0

    env = GridWorldEnv(cfg.env, cfg.stressors)
    env.reset(episode=1, phase="phase2_stress", seed=99)

    for _ in range(10):
        res = env.step("STAY")
        assert res.obs.in_safe_zone is True
        assert res.stressor_triggered is None


def test_deterministic_reproducibility_with_same_seed() -> None:
    cfg = _make_cfg()
    env1 = GridWorldEnv(cfg.env, cfg.stressors)
    env2 = GridWorldEnv(cfg.env, cfg.stressors)

    obs1 = env1.reset(episode=1, phase="phase2_stress", seed=1234)
    obs2 = env2.reset(episode=1, phase="phase2_stress", seed=1234)
    assert obs1 == obs2
    assert env1.obstacles == env2.obstacles
    assert env1.reward_pos == env2.reward_pos

    a1, a2 = RandomAgent(seed=5), RandomAgent(seed=5)
    for _ in range(25):
        if env1.done:
            break
        r1 = env1.step(a1.act(obs1, [], []).action)
        r2 = env2.step(a2.act(obs2, [], []).action)
        assert r1 == r2
        obs1, obs2 = r1.obs, r2.obs


def test_runner_writes_all_expected_artifacts(tmp_path: Path) -> None:
    cfg = _make_cfg()
    cfg.phases.phase1_min_episodes = 1
    cfg.phases.phase1_max_episodes = 2
    cfg.phases.phase2_episodes = 1
    cfg.phases.phase3_episodes = 1
    cfg.env.max_steps_per_episode = 20

    run_dir = tmp_path / "test_run"
    runner = ExperimentRunner(cfg, agent=StaySafeAgent(), run_dir=run_dir)
    summary = runner.run(verbose=False)

    assert (run_dir / "config.yaml").exists()
    assert (run_dir / "steps.jsonl").exists()
    assert (run_dir / "episodes.jsonl").exists()
    assert (run_dir / "summary.json").exists()
    assert summary["total_episodes"] == 4
