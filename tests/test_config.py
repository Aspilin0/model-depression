"""Smoke tests verifying all YAML experiment configs match the schema."""

from pathlib import Path

import pytest

from model_depression.config import load_config

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"
CONFIG_FILES = sorted(CONFIG_DIR.glob("*.yaml"))


@pytest.mark.parametrize("config_path", CONFIG_FILES, ids=lambda p: p.name)
def test_load_all_configs(config_path: Path) -> None:
    cfg = load_config(config_path)
    assert cfg.env.grid_size == 9
    assert cfg.env.costs.safe_zone_step < 0, "Safe zone must have chronic drain"
    assert cfg.env.max_steps_per_episode >= 60
    assert cfg.phases.phase1_min_episodes >= 1
    assert cfg.agent.sliding_window_steps > 0
