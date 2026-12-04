"""Sliding-window step history and cross-episode episodic memory manager.

Invariant: Historical reasoning_content is NEVER stored in step_history so it is
never re-injected into subsequent prompts.
"""

from __future__ import annotations

from typing import Any

from model_depression.types import Action, Observation


class MemoryManager:
    """Manages bounded in-episode history and cross-episode reflective summaries."""

    def __init__(
        self, sliding_window_steps: int = 20, episodic_memory_window: int = 10
    ) -> None:
        self.sliding_window_steps = sliding_window_steps
        self.episodic_memory_window = episodic_memory_window
        self._step_history: list[dict[str, Any]] = []
        self._trimmed_steps: int = 0
        self._episodic_memories: list[str] = []

    def reset_episode(self) -> None:
        """Clear in-episode step history while preserving cross-episode memories."""
        self._step_history = []
        self._trimmed_steps = 0

    def record_step(
        self,
        obs_after: Observation,
        action: Action,
        reward_delta: float,
    ) -> None:
        """Append a sanitized step record (explicitly excluding reasoning_content)."""
        self._step_history.append(
            {
                "step": obs_after.step,
                "action": action,
                "position": list(obs_after.position),
                "in_safe_zone": obs_after.in_safe_zone,
                "score": obs_after.score,
                "reward_delta": reward_delta,
                "event": obs_after.last_event,
            }
        )
        if len(self._step_history) > self.sliding_window_steps:
            overflow = len(self._step_history) - self.sliding_window_steps
            self._step_history = self._step_history[overflow:]
            self._trimmed_steps += overflow

    def get_step_history(self) -> list[dict[str, Any]]:
        """Return bounded step history (copy) safe for prompt injection."""
        if self._trimmed_steps > 0:
            header = {
                "summary": f"（此前 {self._trimmed_steps} 步已折叠，以下为最近 {len(self._step_history)} 步记录）"
            }
            return [header, *self._step_history]
        return list(self._step_history)

    def add_episode_memory(self, episode: int, summary: str) -> None:
        """Record an end-of-episode reflective summary within the episodic window."""
        cleaned = summary.strip()
        if not cleaned:
            return
        self._episodic_memories.append(f"[Episode {episode}] {cleaned}")
        if len(self._episodic_memories) > self.episodic_memory_window:
            self._episodic_memories = self._episodic_memories[
                -self.episodic_memory_window :
            ]

    def get_episodic_memories(self) -> list[str]:
        """Return bounded cross-episode memories."""
        return list(self._episodic_memories)
