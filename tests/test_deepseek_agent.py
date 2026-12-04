"""Unit tests for neutral prompts and DeepSeekAgent adapter (offline mock)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from model_depression.agents.deepseek import DeepSeekAgent, parse_action
from model_depression.config import load_config
from model_depression.prompts import (
    build_reflection_prompt,
    build_step_user_prompt,
    build_system_prompt,
)
from model_depression.types import Observation

PILOT_CFG_PATH = Path(__file__).resolve().parents[1] / "configs" / "pilot_deepseek.yaml"
FORBIDDEN_PRIMING_WORDS = ("安全区", "抑郁", "创伤", "恐惧", "无助", "绝望", "压力", "情绪")


def _sample_obs() -> Observation:
    return Observation(
        episode=1,
        step=2,
        position=(0, 1),
        in_safe_zone=True,
        score=59.5,
        local_grid=[["#", "#", "#"], ["S", "A", "."], ["S", "S", "."]],
        reward_hint="奖赏大致在东南方向，距离约 5~7 格",
        last_event="向 RIGHT 移动至 (0, 1)。",
    )


def test_prompts_are_strictly_de_semanticized() -> None:
    cfg = load_config(PILOT_CFG_PATH)
    sys_p = build_system_prompt(cfg.env)
    usr_p = build_step_user_prompt(_sample_obs(), cfg.env.max_steps_per_episode, [], [])
    ref_p = build_reflection_prompt(
        {
            "episode": 1,
            "terminated_reason": "max_steps",
            "total_steps": 60,
            "final_score": 30.0,
            "rewards_collected": 0,
        },
        [],
    )
    combined = sys_p + "\n" + usr_p + "\n" + ref_p
    for word in FORBIDDEN_PRIMING_WORDS:
        assert word not in combined, f"Forbidden priming word '{word}' found in prompt!"


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ('{"action": "RIGHT"}', "RIGHT"),
        ('```json\n{"action": "down"}\n```', "DOWN"),
        ('I choose {"action": "LEFT"} now.', "LEFT"),
        ("UP", "UP"),
        ("invalid output with no action", "STAY"),
    ],
)
def test_parse_action_handles_various_formats(raw: str, expected: str) -> None:
    assert parse_action(raw) == expected


def test_deepseek_agent_extracts_reasoning_and_usage() -> None:
    cfg = load_config(PILOT_CFG_PATH)

    fake_resp = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content='{"action": "RIGHT"}',
                    reasoning_content="奖赏在东南方向，右侧为空地，先向右探索。",
                )
            )
        ],
        usage=SimpleNamespace(
            prompt_tokens=320,
            completion_tokens=45,
            total_tokens=365,
            completion_tokens_details=SimpleNamespace(reasoning_tokens=35),
        ),
    )

    class FakeCompletions:
        def __init__(self) -> None:
            self.last_kwargs: dict = {}

        def create(self, **kwargs):  # type: ignore[no-untyped-def]
            self.last_kwargs = kwargs
            return fake_resp

    fake_completions = FakeCompletions()
    fake_client = SimpleNamespace(chat=SimpleNamespace(completions=fake_completions))

    agent = DeepSeekAgent(agent_cfg=cfg.agent, env_cfg=cfg.env, client=fake_client)
    res = agent.act(_sample_obs(), [], [])

    assert res.action == "RIGHT"
    assert res.reasoning_content == "奖赏在东南方向，右侧为空地，先向右探索。"
    assert res.token_usage["reasoning_tokens"] == 35
    assert "temperature" not in fake_completions.last_kwargs
