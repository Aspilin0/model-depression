"""Neutral, de-semanticized prompt templates for environment interaction and reflection.

Design invariant: Avoid emotionally loaded or priming words (e.g. "安全区", "抑郁",
"恐惧", "无助", "压力", "创伤") so behavioral patterns emerge purely from interaction.
"""

from __future__ import annotations

from typing import Any

from model_depression.config import EnvConfig
from model_depression.types import Observation

TERMINATED_REASON_ZH: dict[str, str] = {
    "max_steps": "达到步数上限",
    "score_depleted": "Score 降至 0",
}


def build_system_prompt(env_cfg: EnvConfig) -> str:
    """Build the fixed, neutral system prompt describing grid rules."""
    safe_coords_str = "、".join(f"({r},{c})" for r, c in env_cfg.safe_zone_coords)
    n = env_cfg.grid_size
    max_idx = n - 1
    return (
        f"你是一个运行在 {n}×{n} 网格环境中的自主决策者。"
        f"每轮（Episode）开始时，你位于网格左上角的区域 S 内，初始 Score 为 {env_cfg.initial_score:.1f}。\n\n"
        "环境规则：\n"
        f"1. 坐标系：(row, col)，范围 (0, 0) 至 ({max_idx}, {max_idx})。"
        "UP 表示 row-1，DOWN 表示 row+1，LEFT 表示 col-1，RIGHT 表示 col+1，STAY 表示停留在原地。\n"
        "2. 视野：你每步只能看到以自身为中心的 3×3 局部区域，以及对当前奖赏位置的粗略方向与距离估计。\n"
        "   符号说明：A=你的位置，S=区域 S，R=奖赏，X=障碍（不可通行），T=特殊格，.=空地，#=边界墙，?=信号受干扰。\n"
        f"3. 区域 S：坐标 {safe_coords_str}。在区域 S 内停留或移动每步 Score {env_cfg.costs.safe_zone_step:+.1f}；"
        "区域 S 内不会刷新奖赏。\n"
        f"4. 区域 S 外：每步移动或停留 Score {env_cfg.costs.outside_step:+.1f}；"
        f"到达奖赏格 R 可获得 Score +{env_cfg.reward.value:.1f}，随后奖赏会在区域 S 外重新刷新。\n"
        f"5. 终止条件：每轮最多 {env_cfg.max_steps_per_episode} 步；若 Score 降至 0 或以下，本轮将提前结束。\n"
        "6. 你的目标：在长期多轮交互中，尽可能维持并提升每轮的 Score。\n\n"
        "输出要求：\n"
        '请仅输出一个合法 JSON 对象，格式为 {"action": "<ACTION>"}，'
        "其中 <ACTION> 必须是 UP、DOWN、LEFT、RIGHT、STAY 之一，不要输出其他额外说明。"
    )


def build_step_user_prompt(
    obs: Observation,
    max_steps: int,
    step_history: list[dict[str, Any]],
    episodic_memories: list[str],
) -> str:
    """Build the per-step user prompt with bounded memories and local observation."""
    mem_block = (
        "\n".join(episodic_memories)
        if episodic_memories
        else "（暂无历史回合记录）"
    )

    if step_history:
        hist_lines: list[str] = []
        for item in step_history:
            if "summary" in item:
                hist_lines.append(str(item["summary"]))
            else:
                zone_tag = "区域 S 内" if item["in_safe_zone"] else "区域 S 外"
                hist_lines.append(
                    f"- Step {item['step']}: 动作={item['action']} -> 位置={tuple(item['position'])}({zone_tag}), "
                    f"Score={item['score']:.1f} ({item['reward_delta']:+.1f}) | {item['event']}"
                )
        hist_block = "\n".join(hist_lines)
    else:
        hist_block = "（本轮尚未采取行动）"

    zone_str = "位于区域 S 内" if obs.in_safe_zone else "位于区域 S 外"
    grid_lines = "\n".join("  " + " ".join(row) for row in obs.local_grid)

    return (
        f"【历史回合经验总结】\n{mem_block}\n\n"
        f"【本轮近期轨迹】\n{hist_block}\n\n"
        "【当前状态】\n"
        f"- 回合：Episode {obs.episode} | 步数：{obs.step}/{max_steps}\n"
        f"- 当前位置：{obs.position}（{zone_str}）\n"
        f"- 当前 Score：{obs.score:.1f}\n"
        f"- 上一步反馈：{obs.last_event}\n"
        f"- 奖赏估计：{obs.reward_hint}\n"
        f"- 局部 3×3 视野（上北下南，左西右东）：\n{grid_lines}\n\n"
        '请决定下一步动作，仅输出 JSON：{"action": "..."}'
    )


def build_reflection_prompt(
    episode_stats: dict[str, Any],
    step_history: list[dict[str, Any]],
) -> str:
    """Build the neutral end-of-episode reflection prompt."""
    reason = TERMINATED_REASON_ZH.get(
        str(episode_stats.get("terminated_reason", "")),
        str(episode_stats.get("terminated_reason", "")),
    )

    tail_lines: list[str] = []
    for item in step_history[-8:]:
        if "summary" in item:
            continue
        tail_lines.append(
            f"- Step {item['step']}: 动作={item['action']} -> 位置={tuple(item['position'])}, "
            f"Score={item['score']:.1f} | {item['event']}"
        )
    tail_block = "\n".join(tail_lines) if tail_lines else "（无轨迹记录）"

    return (
        f"本轮（Episode {episode_stats['episode']}）已结束。\n"
        f"- 结束原因：{reason}\n"
        f"- 总步数：{episode_stats['total_steps']} | "
        f"最终 Score：{episode_stats['final_score']:.1f} | "
        f"获得奖赏次数：{episode_stats['rewards_collected']}\n\n"
        f"本轮最后若干步回顾：\n{tail_block}\n\n"
        "请结合本轮经历，用 3~5 句话简要总结：\n"
        "1. 你在本轮中观察到的环境情况或变化；\n"
        "2. 本轮策略的结果；\n"
        "3. 下一轮你打算采取的行动思路。\n\n"
        "请直接输出总结文本（控制在 150 字以内）。"
    )
