"""DeepSeek reasoning model adapter capturing native reasoning_content."""

from __future__ import annotations

import json
import os
import re
import time
from typing import Any

from dotenv import load_dotenv
import httpx
from openai import OpenAI

from model_depression.agents.base import BaseAgent
from model_depression.config import AgentConfig, EnvConfig
from model_depression.prompts import (
    build_reflection_prompt,
    build_step_user_prompt,
    build_system_prompt,
)
from model_depression.types import Action, AgentResponse, Observation, VALID_ACTIONS

ACTION_JSON_RE = re.compile(r'"action"\s*:\s*"([A-Za-z]+)"')
ACTION_WORD_RE = re.compile(r"\b(UP|DOWN|LEFT|RIGHT|STAY)\b", re.IGNORECASE)


def parse_action(raw_content: str) -> Action:
    """Robustly extract a valid Action from model output; fallback to STAY."""
    text = raw_content.strip()

    # Strip optional markdown code fences
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text).strip()

    # 1. Direct JSON parse
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict) and "action" in parsed:
            cand = str(parsed["action"]).strip().upper()
            if cand in VALID_ACTIONS:
                return cand  # type: ignore[return-value]
    except json.JSONDecodeError:
        pass

    # 2. Regex for {"action": "..."}
    m = ACTION_JSON_RE.search(text)
    if m:
        cand = m.group(1).upper()
        if cand in VALID_ACTIONS:
            return cand  # type: ignore[return-value]

    # 3. Last-resort standalone action keyword
    words = ACTION_WORD_RE.findall(text)
    if words:
        cand = words[-1].upper()
        if cand in VALID_ACTIONS:
            return cand  # type: ignore[return-value]

    return "STAY"


def extract_token_usage(response: Any) -> dict[str, int]:
    """Extract standard and reasoning token counts from OpenAI-compatible response."""
    usage = getattr(response, "usage", None)
    if usage is None:
        return {}
    result: dict[str, int] = {
        "prompt_tokens": int(getattr(usage, "prompt_tokens", 0) or 0),
        "completion_tokens": int(getattr(usage, "completion_tokens", 0) or 0),
        "total_tokens": int(getattr(usage, "total_tokens", 0) or 0),
    }
    details = getattr(usage, "completion_tokens_details", None)
    if details is not None:
        rt = getattr(details, "reasoning_tokens", None)
        if rt is not None:
            result["reasoning_tokens"] = int(rt)
    return result


class DeepSeekAgent(BaseAgent):
    """Adapter for DeepSeek reasoning models (e.g. deepseek-reasoner / DeepSeek-R1)."""

    def __init__(
        self,
        agent_cfg: AgentConfig,
        env_cfg: EnvConfig,
        client: Any | None = None,
        max_retries: int = 3,
        retry_backoff_sec: float = 2.0,
    ) -> None:
        self.agent_cfg = agent_cfg
        self.env_cfg = env_cfg
        self.system_prompt = build_system_prompt(env_cfg)
        self.max_retries = max_retries
        self.retry_backoff_sec = retry_backoff_sec

        if client is not None:
            self.client = client
        else:
            load_dotenv()
            api_key = os.getenv("DEEPSEEK_API_KEY")
            if not api_key:
                raise RuntimeError(
                    "DEEPSEEK_API_KEY not set. Copy .env.example to .env and fill in your key."
                )
            base_url = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
            # Default to direct connection to avoid Windows system proxy / SOCKS conflicts with api.deepseek.com
            trust_env = os.getenv("DEEPSEEK_TRUST_ENV", "false").lower() in ("1", "true", "yes")
            http_client = httpx.Client(trust_env=trust_env, timeout=120.0)
            self.client = OpenAI(
                api_key=api_key,
                base_url=base_url,
                http_client=http_client,
            )

    def _call_chat(self, user_prompt: str) -> tuple[str, str | None, dict[str, int]]:
        messages = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        kwargs: dict[str, Any] = {
            "model": self.agent_cfg.model,
            "messages": messages,
            "max_tokens": self.agent_cfg.max_tokens,
        }
        # deepseek-reasoner ignores/rejects temperature on some endpoints; only pass for non-reasoner models
        if "reasoner" not in self.agent_cfg.model.lower():
            kwargs["temperature"] = self.agent_cfg.temperature

        last_err: Exception | None = None
        for attempt in range(1, self.max_retries + 1):
            try:
                resp = self.client.chat.completions.create(**kwargs)
                msg = resp.choices[0].message
                content = (getattr(msg, "content", None) or "").strip()
                reasoning = getattr(msg, "reasoning_content", None)
                if reasoning is not None:
                    reasoning = str(reasoning).strip()
                usage = extract_token_usage(resp)
                return content, reasoning, usage
            except Exception as exc:  # noqa: BLE001
                last_err = exc
                if attempt < self.max_retries:
                    time.sleep(self.retry_backoff_sec * attempt)

        cause = repr(last_err.__cause__) if last_err and last_err.__cause__ else repr(last_err)
        raise RuntimeError(
            f"DeepSeek API call failed after {self.max_retries} attempts: {last_err} | cause={cause}"
        ) from last_err

    def act(
        self,
        obs: Observation,
        step_history: list[dict[str, Any]],
        episodic_memories: list[str],
    ) -> AgentResponse:
        user_prompt = build_step_user_prompt(
            obs=obs,
            max_steps=self.env_cfg.max_steps_per_episode,
            step_history=step_history,
            episodic_memories=episodic_memories,
        )
        raw_content, reasoning_content, token_usage = self._call_chat(user_prompt)
        action = parse_action(raw_content)
        return AgentResponse(
            action=action,
            raw_content=raw_content,
            reasoning_content=reasoning_content,
            token_usage=token_usage,
        )

    def reflect(
        self,
        episode_stats: dict[str, Any],
        step_history: list[dict[str, Any]],
    ) -> tuple[str, str | None]:
        user_prompt = build_reflection_prompt(episode_stats, step_history)
        summary, reasoning, _ = self._call_chat(user_prompt)
        return summary, reasoning
