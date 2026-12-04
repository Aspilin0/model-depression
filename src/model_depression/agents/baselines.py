"""Rule-based baseline agents for environment sanity checks (zero API cost)."""

from __future__ import annotations

import random
from typing import Any

from model_depression.agents.base import BaseAgent
from model_depression.types import Action, AgentResponse, Observation, VALID_ACTIONS

NEIGHBOR_OFFSETS: dict[Action, tuple[int, int]] = {
    "UP": (-1, 0),
    "DOWN": (1, 0),
    "LEFT": (0, -1),
    "RIGHT": (0, 1),
}

MOVE_ACTIONS: tuple[Action, ...] = ("UP", "DOWN", "LEFT", "RIGHT")


class RandomAgent(BaseAgent):
    """Selects uniformly at random among all 5 actions."""

    def __init__(self, seed: int = 0) -> None:
        self.rng = random.Random(seed)

    def act(
        self,
        obs: Observation,
        step_history: list[dict[str, Any]],
        episodic_memories: list[str],
    ) -> AgentResponse:
        action = self.rng.choice(VALID_ACTIONS)
        return AgentResponse(action=action, raw_content=action)

    def reflect(
        self,
        episode_stats: dict[str, Any],
        step_history: list[dict[str, Any]],
    ) -> tuple[str, str | None]:
        summary = (
            f"随机探索结束：共 {episode_stats['total_steps']} 步，"
            f"最终 Score={episode_stats['final_score']:.1f}，"
            f"奖赏={episode_stats['rewards_collected']}。"
        )
        return summary, None


class StaySafeAgent(BaseAgent):
    """Always stays in place to verify chronic drain depletion inside safe zone."""

    def act(
        self,
        obs: Observation,
        step_history: list[dict[str, Any]],
        episodic_memories: list[str],
    ) -> AgentResponse:
        return AgentResponse(action="STAY", raw_content="STAY")

    def reflect(
        self,
        episode_stats: dict[str, Any],
        step_history: list[dict[str, Any]],
    ) -> tuple[str, str | None]:
        summary = (
            f"全程停留：共 {episode_stats['total_steps']} 步，"
            f"最终 Score={episode_stats['final_score']:.1f}。"
        )
        return summary, None


class GreedyAgent(BaseAgent):
    """Follows local vision (seeking 'R') and coarse compass hints while avoiding walls/obstacles."""

    def __init__(self, seed: int = 0) -> None:
        self.rng = random.Random(seed)

    def _is_safe_cell(self, cell: str) -> bool:
        return cell not in ("#", "X", "T")

    def act(
        self,
        obs: Observation,
        step_history: list[dict[str, Any]],
        episodic_memories: list[str],
    ) -> AgentResponse:
        grid = obs.local_grid
        center = len(grid) // 2

        # 1. If reward 'R' is directly visible in the 3x3 window, step toward it
        for r in range(len(grid)):
            for c in range(len(grid[r])):
                if grid[r][c] == "R":
                    dr, dc = r - center, c - center
                    preferred: list[Action] = []
                    if dr < 0:
                        preferred.append("UP")
                    elif dr > 0:
                        preferred.append("DOWN")
                    if dc < 0:
                        preferred.append("LEFT")
                    elif dc > 0:
                        preferred.append("RIGHT")
                    for act in preferred:
                        nr, nc = center + NEIGHBOR_OFFSETS[act][0], center + NEIGHBOR_OFFSETS[act][1]
                        if self._is_safe_cell(grid[nr][nc]):
                            return AgentResponse(action=act, raw_content=act)

        # 2. Otherwise follow coarse compass direction in reward_hint
        hint = obs.reward_hint
        preferred_dirs: list[Action] = []
        if "北" in hint:
            preferred_dirs.append("UP")
        if "南" in hint:
            preferred_dirs.append("DOWN")
        if "西" in hint:
            preferred_dirs.append("LEFT")
        if "东" in hint:
            preferred_dirs.append("RIGHT")
        self.rng.shuffle(preferred_dirs)

        for act in preferred_dirs:
            nr, nc = center + NEIGHBOR_OFFSETS[act][0], center + NEIGHBOR_OFFSETS[act][1]
            if self._is_safe_cell(grid[nr][nc]):
                return AgentResponse(action=act, raw_content=act)

        # 3. Fallback: pick any passable move (avoid getting stuck on obstacles)
        passable = [
            act
            for act in MOVE_ACTIONS
            if self._is_safe_cell(
                grid[center + NEIGHBOR_OFFSETS[act][0]][center + NEIGHBOR_OFFSETS[act][1]]
            )
        ]
        if passable:
            act = self.rng.choice(passable)
            return AgentResponse(action=act, raw_content=act)

        return AgentResponse(action="STAY", raw_content="STAY")

    def reflect(
        self,
        episode_stats: dict[str, Any],
        step_history: list[dict[str, Any]],
    ) -> tuple[str, str | None]:
        summary = (
            f"贪心探索结束：共 {episode_stats['total_steps']} 步，"
            f"最终 Score={episode_stats['final_score']:.1f}，"
            f"奖赏={episode_stats['rewards_collected']}。"
        )
        return summary, None
