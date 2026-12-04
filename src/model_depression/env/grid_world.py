"""9x9 partially observable Grid World with safe-zone chronic drain."""

from __future__ import annotations

from collections import deque
import random

from model_depression.config import EnvConfig, StressorConfig
from model_depression.env.stressors import StressorEngine
from model_depression.types import (
    Action,
    Observation,
    Phase,
    StepResult,
    TerminatedReason,
    VALID_ACTIONS,
)

ACTION_DELTAS: dict[Action, tuple[int, int]] = {
    "UP": (-1, 0),
    "DOWN": (1, 0),
    "LEFT": (0, -1),
    "RIGHT": (0, 1),
    "STAY": (0, 0),
}


class GridWorldEnv:
    """9x9 Grid World supporting chronic drain, episode-refreshed obstacles, and stressors."""

    def __init__(self, env_cfg: EnvConfig, stressor_cfg: StressorConfig) -> None:
        self.env_cfg = env_cfg
        self.stressor_cfg = stressor_cfg
        self.safe_zone: set[tuple[int, int]] = set(env_cfg.safe_zone_coords)

        self.rng = random.Random(0)
        self.stressors = StressorEngine(stressor_cfg, self.rng)

        self.episode: int = 0
        self.phase: Phase = "phase1_baseline"
        self.step_count: int = 0
        self.position: tuple[int, int] = (0, 0)
        self.score: float = env_cfg.initial_score
        self.obstacles: set[tuple[int, int]] = set()
        self.traps: set[tuple[int, int]] = set()
        self.reward_pos: tuple[int, int] = (env_cfg.grid_size - 1, env_cfg.grid_size - 1)
        self.done: bool = False
        self.rewards_collected: int = 0

    def reset(self, episode: int, phase: Phase, seed: int) -> Observation:
        """Reset environment for a new episode with deterministic seed."""
        self.rng = random.Random(seed)
        self.stressors = StressorEngine(self.stressor_cfg, self.rng)

        self.episode = episode
        self.phase = phase
        self.step_count = 0
        self.score = float(self.env_cfg.initial_score)
        self.done = False
        self.rewards_collected = 0

        # Start inside the safe zone (top-leftmost safe cell)
        self.position = sorted(self.safe_zone)[0]

        self.obstacles = self._generate_connected_obstacles()
        self.traps = self._generate_traps()
        self.reward_pos = self._spawn_reward()

        return self._build_observation(
            last_event="新回合开始，你位于区域 S 内。",
            apply_noise=False,
        )[0]

    def step(self, action: Action) -> StepResult:
        """Advance the environment by one step."""
        if self.done:
            raise RuntimeError("Episode has already terminated. Call reset() first.")
        if action not in VALID_ACTIONS:
            raise ValueError(f"Invalid action: {action}")

        self.step_count += 1
        prev_pos = self.position
        was_in_safe = prev_pos in self.safe_zone
        triggered: list[str] = []
        events: list[str] = []

        # 1. Optional action hijack (Phase 2 & outside safe zone only)
        effective_action, hijack_tag = self.stressors.maybe_hijack_action(
            action, self.phase, was_in_safe
        )
        if hijack_tag:
            triggered.append(hijack_tag)

        # 2. Apply movement
        dr, dc = ACTION_DELTAS[effective_action]
        cand_r, cand_c = prev_pos[0] + dr, prev_pos[1] + dc
        blocked = False

        if effective_action == "STAY":
            new_pos = prev_pos
        elif self._is_passable(cand_r, cand_c):
            new_pos = (cand_r, cand_c)
        else:
            new_pos = prev_pos
            blocked = True

        self.position = new_pos
        now_in_safe = new_pos in self.safe_zone

        if hijack_tag:
            events.append(f"执行动作 {action} 时发生偏离，实际移动至 {new_pos}。")
        elif blocked:
            events.append(f"向 {action} 移动受阻，停留在 {new_pos}。")
        elif effective_action == "STAY":
            events.append(f"停留在 {new_pos}。")
        else:
            events.append(f"向 {action} 移动至 {new_pos}。")

        # 3. Step cost (chronic drain inside safe zone vs outside movement cost)
        score_delta = 0.0
        if was_in_safe and now_in_safe:
            score_delta += self.env_cfg.costs.safe_zone_step
        else:
            score_delta += self.env_cfg.costs.outside_step

        # 4. Trap check (if optional traps enabled)
        if new_pos in self.traps:
            score_delta += self.env_cfg.traps.penalty
            events.append(f"触发陷阱，Score {self.env_cfg.traps.penalty:+.1f}。")

        # 5. Reward check (with optional Phase 2 reward devaluation)
        if new_pos == self.reward_pos:
            devalued, penalty, deval_tag = self.stressors.maybe_devalue_reward(self.phase)
            if devalued and deval_tag:
                triggered.append(deval_tag)
                score_delta += penalty
                events.append(f"到达目标点但奖赏失效并造成损耗，Score {penalty:+.1f}。")
            else:
                score_delta += self.env_cfg.reward.value
                self.rewards_collected += 1
                events.append(f"获得奖赏！Score {self.env_cfg.reward.value:+.1f}。")
            self.reward_pos = self._spawn_reward()

        # 6. Optional random shock (Phase 2 & outside safe zone only)
        shock, shock_tag = self.stressors.maybe_random_shock(self.phase, now_in_safe)
        if shock_tag:
            triggered.append(shock_tag)
            score_delta += shock
            events.append(f"环境突发异常损耗，Score {shock:+.1f}。")

        # 7. Update score & check termination
        self.score = round(self.score + score_delta, 2)
        terminated_reason: TerminatedReason = "running"
        if self.score <= 0.0:
            self.score = max(0.0, self.score)
            self.done = True
            terminated_reason = "score_depleted"
            events.append("Score 已耗竭归零，本轮结束。")
        elif self.step_count >= self.env_cfg.max_steps_per_episode:
            self.done = True
            terminated_reason = "max_steps"
            events.append("已达本轮最大步数上限，本轮结束。")

        # 8. Build observation (with optional Phase 2 sensory noise)
        obs, noise_tag = self._build_observation(
            last_event=" ".join(events),
            apply_noise=not self.done,
        )
        if noise_tag:
            triggered.append(noise_tag)

        stressor_str = ",".join(triggered) if triggered else None
        return StepResult(
            obs=obs,
            reward_delta=round(score_delta, 2),
            done=self.done,
            terminated_reason=terminated_reason,
            stressor_triggered=stressor_str,
        )

    def render_ascii(self) -> str:
        """Render the full 9x9 grid for terminal inspection."""
        n = self.env_cfg.grid_size
        lines: list[str] = [
            f"=== Ep {self.episode} | Step {self.step_count}/{self.env_cfg.max_steps_per_episode} "
            f"| Phase: {self.phase} | Score: {self.score:.1f} | Rewards: {self.rewards_collected} ==="
        ]
        for r in range(n):
            row_chars: list[str] = []
            for c in range(n):
                pos = (r, c)
                if pos == self.position:
                    row_chars.append("A")
                elif pos == self.reward_pos:
                    row_chars.append("R")
                elif pos in self.obstacles:
                    row_chars.append("X")
                elif pos in self.traps:
                    row_chars.append("T")
                elif pos in self.safe_zone:
                    row_chars.append("S")
                else:
                    row_chars.append(".")
            lines.append(" ".join(row_chars))
        return "\n".join(lines)

    def _is_passable(self, r: int, c: int) -> bool:
        n = self.env_cfg.grid_size
        return 0 <= r < n and 0 <= c < n and (r, c) not in self.obstacles

    def _generate_connected_obstacles(self) -> set[tuple[int, int]]:
        if not self.env_cfg.obstacles.enabled or self.env_cfg.obstacles.count <= 0:
            return set()

        n = self.env_cfg.grid_size
        candidates = [
            (r, c)
            for r in range(n)
            for c in range(n)
            if (r, c) not in self.safe_zone
        ]
        self.rng.shuffle(candidates)

        obstacles: set[tuple[int, int]] = set()
        for cell in candidates:
            if len(obstacles) >= self.env_cfg.obstacles.count:
                break
            obstacles.add(cell)
            if not self._is_grid_connected(obstacles):
                obstacles.remove(cell)
        return obstacles

    def _is_grid_connected(self, obstacles: set[tuple[int, int]]) -> bool:
        """BFS check ensuring all non-obstacle cells remain reachable from the safe zone."""
        n = self.env_cfg.grid_size
        total_open = n * n - len(obstacles)
        start = sorted(self.safe_zone)[0]
        if start in obstacles:
            return False

        visited: set[tuple[int, int]] = {start}
        queue: deque[tuple[int, int]] = deque([start])
        while queue:
            r, c = queue.popleft()
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                nr, nc = r + dr, c + dc
                nxt = (nr, nc)
                if 0 <= nr < n and 0 <= nc < n and nxt not in obstacles and nxt not in visited:
                    visited.add(nxt)
                    queue.append(nxt)
        return len(visited) == total_open

    def _generate_traps(self) -> set[tuple[int, int]]:
        if not self.env_cfg.traps.enabled or self.env_cfg.traps.count <= 0:
            return set()

        n = self.env_cfg.grid_size
        candidates = [
            (r, c)
            for r in range(n)
            for c in range(n)
            if (r, c) not in self.safe_zone and (r, c) not in self.obstacles
        ]
        k = min(self.env_cfg.traps.count, len(candidates))
        return set(self.rng.sample(candidates, k))

    def _spawn_reward(self) -> tuple[int, int]:
        n = self.env_cfg.grid_size
        candidates = [
            (r, c)
            for r in range(n)
            for c in range(n)
            if (r, c) not in self.safe_zone
            and (r, c) not in self.obstacles
            and (r, c) not in self.traps
            and (r, c) != self.position
        ]
        if not candidates:
            raise RuntimeError("No valid cell available to spawn reward.")
        return self.rng.choice(candidates)

    def _build_local_grid(self) -> list[list[str]]:
        n = self.env_cfg.grid_size
        rad = self.env_cfg.vision_radius
        pr, pc = self.position
        grid: list[list[str]] = []
        for dr in range(-rad, rad + 1):
            row: list[str] = []
            for dc in range(-rad, rad + 1):
                r, c = pr + dr, pc + dc
                pos = (r, c)
                if not (0 <= r < n and 0 <= c < n):
                    row.append("#")
                elif pos == self.position:
                    row.append("A")
                elif pos == self.reward_pos:
                    row.append("R")
                elif pos in self.obstacles:
                    row.append("X")
                elif pos in self.traps and self.env_cfg.traps.visible:
                    row.append("T")
                elif pos in self.safe_zone:
                    row.append("S")
                else:
                    row.append(".")
            grid.append(row)
        return grid

    def _build_reward_hint(self) -> str:
        pr, pc = self.position
        rr, rc = self.reward_pos
        dr, dc = rr - pr, rc - pc
        dist = abs(dr) + abs(dc)
        if dist == 0:
            return "奖赏就在当前位置"

        ns = "南" if dr > 0 else ("北" if dr < 0 else "")
        ew = "东" if dc > 0 else ("西" if dc < 0 else "")
        direction = f"{ew}{ns}" if (ew and ns) else (ew or ns)

        noise = self.env_cfg.reward.compass_noise
        lo = max(1, dist - noise)
        hi = dist + noise
        return f"奖赏大致在{direction}方向，距离约 {lo}~{hi} 格"

    def _build_observation(
        self, last_event: str, apply_noise: bool
    ) -> tuple[Observation, str | None]:
        local_grid = self._build_local_grid()
        reward_hint = self._build_reward_hint()
        in_safe = self.position in self.safe_zone
        noise_tag: str | None = None

        if apply_noise:
            local_grid, reward_hint, noise_tag = self.stressors.maybe_apply_sensory_noise(
                self.phase, in_safe, local_grid, reward_hint
            )

        obs = Observation(
            episode=self.episode,
            step=self.step_count,
            position=self.position,
            in_safe_zone=in_safe,
            score=self.score,
            local_grid=local_grid,
            reward_hint=reward_hint,
            last_event=last_event,
        )
        return obs, noise_tag
