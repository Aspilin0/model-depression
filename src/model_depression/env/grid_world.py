"""9x9 Grid World environment (to be implemented in Stage 2)."""

from __future__ import annotations

from model_depression.config import EnvConfig, StressorConfig
from model_depression.types import Action, Observation, Phase, StepResult


class GridWorldEnv:
    """Partially observable 9x9 Grid World with safe-zone chronic drain."""

    def __init__(self, env_cfg: EnvConfig, stressor_cfg: StressorConfig) -> None:
        self.env_cfg = env_cfg
        self.stressor_cfg = stressor_cfg

    def reset(self, episode: int, phase: Phase, seed: int) -> Observation:
        raise NotImplementedError("Implemented in Stage 2.")

    def step(self, action: Action) -> StepResult:
        raise NotImplementedError("Implemented in Stage 2.")

    def render_ascii(self) -> str:
        raise NotImplementedError("Implemented in Stage 2.")
