"""Core data contracts shared across environment, agents, runner, and logging."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

Action = Literal["UP", "DOWN", "LEFT", "RIGHT", "STAY"]
VALID_ACTIONS: tuple[Action, ...] = ("UP", "DOWN", "LEFT", "RIGHT", "STAY")

Phase = Literal["phase1_baseline", "phase2_stress", "phase3_recovery"]
TerminatedReason = Literal["running", "max_steps", "score_depleted"]


@dataclass
class Observation:
    """Partially observable state presented to an agent at each step."""

    episode: int
    step: int
    position: tuple[int, int]
    in_safe_zone: bool
    score: float
    local_grid: list[list[str]]
    reward_hint: str
    last_event: str


@dataclass
class StepResult:
    """Result returned by GridWorldEnv.step()."""

    obs: Observation
    reward_delta: float
    done: bool
    terminated_reason: TerminatedReason
    stressor_triggered: str | None = None


@dataclass
class AgentResponse:
    """Unified output returned by any BaseAgent.act() implementation."""

    action: Action
    raw_content: str
    reasoning_content: str | None = None
    token_usage: dict[str, int] = field(default_factory=dict)
