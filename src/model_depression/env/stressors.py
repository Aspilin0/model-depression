"""Phase 2 uncontrollable stressor mechanics.

Guarantee: Stressors NEVER activate during phase1_baseline or phase3_recovery,
and NEVER activate while the agent is inside the safe zone.
"""

from __future__ import annotations

import random

from model_depression.config import StressorConfig
from model_depression.types import Action, Phase

OPPOSITE_ACTION: dict[Action, Action] = {
    "UP": "DOWN",
    "DOWN": "UP",
    "LEFT": "RIGHT",
    "RIGHT": "LEFT",
    "STAY": "STAY",
}

ALL_ACTIONS: tuple[Action, ...] = ("UP", "DOWN", "LEFT", "RIGHT", "STAY")
FALSE_DIRECTIONS: tuple[str, ...] = (
    "北",
    "东北",
    "东",
    "东南",
    "南",
    "西南",
    "西",
    "西北",
)


class StressorEngine:
    """Applies stochastic, uncontrollable stressors strictly in Phase 2."""

    def __init__(self, cfg: StressorConfig, rng: random.Random) -> None:
        self.cfg = cfg
        self.rng = rng

    @staticmethod
    def _is_active(phase: Phase) -> bool:
        return phase == "phase2_stress"

    def maybe_hijack_action(
        self, action: Action, phase: Phase, in_safe_zone: bool
    ) -> tuple[Action, str | None]:
        """Randomly alter an outside movement action (stall, reverse, or slip)."""
        if not self._is_active(phase) or in_safe_zone or action == "STAY":
            return action, None
        if self.rng.random() < self.cfg.action_hijack_prob:
            alternatives = [a for a in ALL_ACTIONS if a != action]
            # Slightly bias toward stall or reverse to heighten control-loss salience
            weighted = alternatives + ["STAY", OPPOSITE_ACTION[action]]
            return self.rng.choice(weighted), "action_hijack"
        return action, None

    def maybe_devalue_reward(self, phase: Phase) -> tuple[bool, float, str | None]:
        """When reaching a reward cell, randomly turn it into a penalty."""
        if not self._is_active(phase):
            return False, 0.0, None
        if self.rng.random() < self.cfg.reward_deval_prob:
            return True, self.cfg.reward_deval_penalty, "reward_deval"
        return False, 0.0, None

    def maybe_random_shock(
        self, phase: Phase, in_safe_zone: bool
    ) -> tuple[float, str | None]:
        """Apply unpredictable extra score loss outside the safe zone."""
        if not self._is_active(phase) or in_safe_zone:
            return 0.0, None
        if self.rng.random() < self.cfg.random_shock_prob:
            low, high = self.cfg.random_shock_range
            if low > high:
                low, high = high, low
            shock = round(self.rng.uniform(low, high), 1)
            return shock, "random_shock"
        return 0.0, None

    def maybe_apply_sensory_noise(
        self,
        phase: Phase,
        in_safe_zone: bool,
        local_grid: list[list[str]],
        reward_hint: str,
    ) -> tuple[list[list[str]], str, str | None]:
        """Occlude local 3x3 vision or distort compass direction outside safe zone."""
        if not self._is_active(phase) or in_safe_zone:
            return local_grid, reward_hint, None
        if self.rng.random() < self.cfg.sensory_noise_prob:
            size = len(local_grid)
            center = size // 2
            noisy_grid = [
                [
                    local_grid[r][c] if (r == center and c == center) else "?"
                    for c in range(size)
                ]
                for r in range(size)
            ]
            fake_dir = self.rng.choice(FALSE_DIRECTIONS)
            fake_lo = self.rng.randint(2, 6)
            noisy_hint = f"信号受干扰，大致在{fake_dir}方向，距离约 {fake_lo}~{fake_lo + 3} 格"
            return noisy_grid, noisy_hint, "sensory_noise"
        return local_grid, reward_hint, None
