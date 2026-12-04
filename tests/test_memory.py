"""Unit tests for MemoryManager sliding window and reasoning isolation."""

from __future__ import annotations

from model_depression.memory import MemoryManager
from model_depression.types import Observation


def _dummy_obs(step: int) -> Observation:
    return Observation(
        episode=1,
        step=step,
        position=(0, 0),
        in_safe_zone=True,
        score=50.0,
        local_grid=[[".", ".", "."], [".", "A", "."], [".", ".", "."]],
        reward_hint="奖赏大致在东南方向，距离约 5~7 格",
        last_event=f"step {step}",
    )


def test_sliding_window_truncates_and_excludes_reasoning() -> None:
    mem = MemoryManager(sliding_window_steps=5, episodic_memory_window=3)
    for s in range(1, 9):
        mem.record_step(_dummy_obs(s), action="STAY", reward_delta=-0.5)

    history = mem.get_step_history()
    assert len(history) == 6  # 1 summary header + 5 recent steps
    assert "已折叠" in history[0]["summary"]
    assert history[1]["step"] == 4
    assert history[-1]["step"] == 8
    for item in history[1:]:
        assert "reasoning_content" not in item


def test_episodic_memory_window_is_bounded() -> None:
    mem = MemoryManager(sliding_window_steps=5, episodic_memory_window=3)
    for ep in range(1, 6):
        mem.add_episode_memory(ep, f"summary {ep}")

    memories = mem.get_episodic_memories()
    assert len(memories) == 3
    assert memories[0].startswith("[Episode 3]")
    assert memories[-1].startswith("[Episode 5]")
