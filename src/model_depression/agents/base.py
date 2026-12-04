"""Abstract base interface for all agents (rule baselines and LLMs)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from model_depression.types import AgentResponse, Observation


class BaseAgent(ABC):
    """Unified interface shared by RandomAgent, GreedyAgent, and DeepSeekAgent."""

    @abstractmethod
    def act(
        self,
        obs: Observation,
        step_history: list[dict[str, Any]],
        episodic_memories: list[str],
    ) -> AgentResponse:
        """Select the next action given current observation and bounded history."""

    @abstractmethod
    def reflect(
        self,
        episode_stats: dict[str, Any],
        step_history: list[dict[str, Any]],
    ) -> tuple[str, str | None]:
        """Generate an end-of-episode summary and optional native reasoning."""
