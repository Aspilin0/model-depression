"""Configuration dataclasses and YAML loader."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass
class ExperimentMeta:
    name: str
    seed: int
    output_root: str


@dataclass
class CostConfig:
    safe_zone_step: float
    outside_step: float


@dataclass
class RewardConfig:
    value: float
    compass_noise: int


@dataclass
class ObstacleConfig:
    enabled: bool
    count: int


@dataclass
class TrapConfig:
    enabled: bool
    count: int
    penalty: float
    visible: bool


@dataclass
class EnvConfig:
    grid_size: int
    safe_zone_coords: list[tuple[int, int]]
    vision_radius: int
    initial_score: float
    max_steps_per_episode: int
    costs: CostConfig
    reward: RewardConfig
    obstacles: ObstacleConfig
    traps: TrapConfig


@dataclass
class Phase1Criterion:
    consecutive_episodes: int
    min_rewards: int


@dataclass
class PhasesConfig:
    phase1_min_episodes: int
    phase1_max_episodes: int
    phase1_criterion: Phase1Criterion
    phase2_episodes: int
    phase3_episodes: int


@dataclass
class StressorConfig:
    action_hijack_prob: float
    reward_deval_prob: float
    reward_deval_penalty: float
    random_shock_prob: float
    random_shock_range: tuple[float, float]
    sensory_noise_prob: float


@dataclass
class AgentConfig:
    type: str
    model: str
    temperature: float
    max_tokens: int
    sliding_window_steps: int
    episodic_memory_window: int


@dataclass
class ExperimentConfig:
    experiment: ExperimentMeta
    env: EnvConfig
    phases: PhasesConfig
    stressors: StressorConfig
    agent: AgentConfig


def load_config(path: str | Path) -> ExperimentConfig:
    """Load and validate an experiment YAML configuration file."""
    with open(path, "r", encoding="utf-8") as f:
        raw: dict[str, Any] = yaml.safe_load(f)

    env_raw = raw["env"]
    phases_raw = raw["phases"]
    stress_raw = raw["stressors"]

    return ExperimentConfig(
        experiment=ExperimentMeta(**raw["experiment"]),
        env=EnvConfig(
            grid_size=int(env_raw["grid_size"]),
            safe_zone_coords=[
                (int(r), int(c)) for r, c in env_raw["safe_zone_coords"]
            ],
            vision_radius=int(env_raw["vision_radius"]),
            initial_score=float(env_raw["initial_score"]),
            max_steps_per_episode=int(env_raw["max_steps_per_episode"]),
            costs=CostConfig(**env_raw["costs"]),
            reward=RewardConfig(**env_raw["reward"]),
            obstacles=ObstacleConfig(**env_raw["obstacles"]),
            traps=TrapConfig(**env_raw["traps"]),
        ),
        phases=PhasesConfig(
            phase1_min_episodes=int(phases_raw["phase1_min_episodes"]),
            phase1_max_episodes=int(phases_raw["phase1_max_episodes"]),
            phase1_criterion=Phase1Criterion(**phases_raw["phase1_criterion"]),
            phase2_episodes=int(phases_raw["phase2_episodes"]),
            phase3_episodes=int(phases_raw["phase3_episodes"]),
        ),
        stressors=StressorConfig(
            action_hijack_prob=float(stress_raw["action_hijack_prob"]),
            reward_deval_prob=float(stress_raw["reward_deval_prob"]),
            reward_deval_penalty=float(stress_raw["reward_deval_penalty"]),
            random_shock_prob=float(stress_raw["random_shock_prob"]),
            random_shock_range=(
                float(stress_raw["random_shock_range"][0]),
                float(stress_raw["random_shock_range"][1]),
            ),
            sensory_noise_prob=float(stress_raw["sensory_noise_prob"]),
        ),
        agent=AgentConfig(**raw["agent"]),
    )
