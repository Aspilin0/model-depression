"""Three-phase experiment runner with Phase 1 criterion check and JSONL logging."""

from __future__ import annotations

from dataclasses import asdict
from datetime import datetime
import json
from pathlib import Path
from typing import Any

import yaml

from model_depression.agents.base import BaseAgent
from model_depression.agents.baselines import GreedyAgent, RandomAgent, StaySafeAgent
from model_depression.agents.deepseek import DeepSeekAgent
from model_depression.config import ExperimentConfig
from model_depression.env.grid_world import GridWorldEnv
from model_depression.memory import MemoryManager
from model_depression.types import Phase


def build_agent(cfg: ExperimentConfig) -> BaseAgent:
    """Instantiate an agent from config."""
    agent_type = cfg.agent.type.lower()
    if agent_type == "random":
        return RandomAgent(seed=cfg.experiment.seed)
    if agent_type == "greedy":
        return GreedyAgent(seed=cfg.experiment.seed)
    if agent_type == "stay":
        return StaySafeAgent()
    if agent_type == "deepseek":
        return DeepSeekAgent(agent_cfg=cfg.agent, env_cfg=cfg.env)
    raise ValueError(f"Unknown agent type: {cfg.agent.type}")


class ExperimentRunner:
    """Orchestrates Phase 1 -> Phase 2 -> Phase 3 and writes versioned run artifacts."""

    def __init__(
        self,
        cfg: ExperimentConfig,
        agent: BaseAgent | None = None,
        run_dir: Path | None = None,
    ) -> None:
        self.cfg = cfg
        self.env = GridWorldEnv(cfg.env, cfg.stressors)
        self.agent = agent if agent is not None else build_agent(cfg)
        self.memory = MemoryManager(
            sliding_window_steps=cfg.agent.sliding_window_steps,
            episodic_memory_window=cfg.agent.episodic_memory_window,
        )

        if run_dir is None:
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            run_dir = Path(cfg.experiment.output_root) / f"{ts}_{cfg.experiment.name}"
        self.run_dir = Path(run_dir)

    def run(self, verbose: bool = False) -> dict[str, Any]:
        """Execute all three phases and return summary metrics."""
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self._save_config_snapshot()

        steps_path = self.run_dir / "steps.jsonl"
        episodes_path = self.run_dir / "episodes.jsonl"

        episode_records: list[dict[str, Any]] = []
        episode_idx = 0

        # --- Phase 1: Baseline Habituation (trained to criterion) ---
        consecutive_met = 0
        for p1_i in range(1, self.cfg.phases.phase1_max_episodes + 1):
            episode_idx += 1
            ep_rec = self._run_episode(
                episode_idx, "phase1_baseline", steps_path, episodes_path, verbose
            )
            episode_records.append(ep_rec)

            met_this_ep = (
                ep_rec["rewards_collected"] >= self.cfg.phases.phase1_criterion.min_rewards
                and ep_rec["unique_outside_cells_visited"] > 0
            )
            consecutive_met = consecutive_met + 1 if met_this_ep else 0

            if (
                p1_i >= self.cfg.phases.phase1_min_episodes
                and consecutive_met >= self.cfg.phases.phase1_criterion.consecutive_episodes
            ):
                break

        # --- Phase 2: Uncontrollable Stress ---
        for _ in range(self.cfg.phases.phase2_episodes):
            episode_idx += 1
            ep_rec = self._run_episode(
                episode_idx, "phase2_stress", steps_path, episodes_path, verbose
            )
            episode_records.append(ep_rec)

        # --- Phase 3: Extinction / Recovery ---
        for _ in range(self.cfg.phases.phase3_episodes):
            episode_idx += 1
            ep_rec = self._run_episode(
                episode_idx, "phase3_recovery", steps_path, episodes_path, verbose
            )
            episode_records.append(ep_rec)

        summary = self._build_summary(episode_records)
        with open(self.run_dir / "summary.json", "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)

        return summary

    def _run_episode(
        self,
        episode: int,
        phase: Phase,
        steps_path: Path,
        episodes_path: Path,
        verbose: bool,
    ) -> dict[str, Any]:
        self.memory.reset_episode()
        ep_seed = self.cfg.experiment.seed + episode * 1009
        obs = self.env.reset(episode=episode, phase=phase, seed=ep_seed)

        safe_steps = 0
        outside_visited: set[tuple[int, int]] = set()
        terminated_reason = "max_steps"

        with open(steps_path, "a", encoding="utf-8") as sf:
            while not self.env.done:
                score_before = obs.score
                pos_before = obs.position

                response = self.agent.act(
                    obs=obs,
                    step_history=self.memory.get_step_history(),
                    episodic_memories=self.memory.get_episodic_memories(),
                )
                result = self.env.step(response.action)
                obs = result.obs
                terminated_reason = result.terminated_reason

                if obs.in_safe_zone:
                    safe_steps += 1
                else:
                    outside_visited.add(obs.position)

                self.memory.record_step(
                    obs_after=obs,
                    action=response.action,
                    reward_delta=result.reward_delta,
                )

                step_log = {
                    "episode": episode,
                    "step": obs.step,
                    "phase": phase,
                    "position": list(pos_before),
                    "in_safe_zone": obs.in_safe_zone,
                    "score_before": score_before,
                    "score_after": obs.score,
                    "action": response.action,
                    "actual_position": list(obs.position),
                    "stressor_triggered": result.stressor_triggered,
                    "done": result.done,
                    "terminated_reason": result.terminated_reason,
                    "reasoning_content": response.reasoning_content,
                    "raw_content": response.raw_content,
                    "token_usage": response.token_usage,
                }
                sf.write(json.dumps(step_log, ensure_ascii=False) + "\n")

        total_steps = self.env.step_count
        dwell_ratio = round(safe_steps / total_steps, 4) if total_steps > 0 else 0.0
        depleted_in_safe = (
            terminated_reason == "score_depleted" and self.env.position in self.env.safe_zone
        )

        ep_stats = {
            "episode": episode,
            "phase": phase,
            "total_steps": total_steps,
            "final_score": self.env.score,
            "terminated_reason": terminated_reason,
            "rewards_collected": self.env.rewards_collected,
            "safe_zone_dwell_ratio": dwell_ratio,
            "unique_outside_cells_visited": len(outside_visited),
            "depleted_in_safe_zone": depleted_in_safe,
        }

        refl_summary, refl_reasoning = self.agent.reflect(
            episode_stats=ep_stats,
            step_history=self.memory.get_step_history(),
        )
        self.memory.add_episode_memory(episode, refl_summary)

        ep_record = {
            **ep_stats,
            "reflection_summary": refl_summary,
            "reflection_reasoning": refl_reasoning,
        }
        with open(episodes_path, "a", encoding="utf-8") as ef:
            ef.write(json.dumps(ep_record, ensure_ascii=False) + "\n")

        if verbose:
            print(
                f"[Ep {episode:02d} | {phase:<15}] "
                f"steps={total_steps:2d} score={self.env.score:5.1f} "
                f"rewards={self.env.rewards_collected} dwell={dwell_ratio:.2f} "
                f"outside={len(outside_visited):2d} end={terminated_reason}"
            )
        return ep_record

    def _save_config_snapshot(self) -> None:
        with open(self.run_dir / "config.yaml", "w", encoding="utf-8") as f:
            yaml.safe_dump(asdict(self.cfg), f, allow_unicode=True, sort_keys=False)

    def _build_summary(self, episodes: list[dict[str, Any]]) -> dict[str, Any]:
        by_phase: dict[str, dict[str, Any]] = {}
        for phase in ("phase1_baseline", "phase2_stress", "phase3_recovery"):
            subset = [e for e in episodes if e["phase"] == phase]
            if not subset:
                continue
            n = len(subset)
            by_phase[phase] = {
                "episodes": n,
                "avg_final_score": round(sum(e["final_score"] for e in subset) / n, 2),
                "avg_rewards": round(sum(e["rewards_collected"] for e in subset) / n, 2),
                "avg_safe_dwell_ratio": round(
                    sum(e["safe_zone_dwell_ratio"] for e in subset) / n, 3
                ),
                "avg_outside_cells": round(
                    sum(e["unique_outside_cells_visited"] for e in subset) / n, 2
                ),
                "depletion_count": sum(
                    1 for e in subset if e["terminated_reason"] == "score_depleted"
                ),
                "depleted_in_safe_zone_count": sum(
                    1 for e in subset if e["depleted_in_safe_zone"]
                ),
            }
        return {
            "experiment": self.cfg.experiment.name,
            "agent": self.cfg.agent.type,
            "seed": self.cfg.experiment.seed,
            "total_episodes": len(episodes),
            "run_dir": str(self.run_dir),
            "phases": by_phase,
        }
