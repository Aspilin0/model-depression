# 架构与接口协议（Architecture & Contracts）

> **状态**：已确认并落地（v0.1）。后续如需改动核心接口或日志 Schema，请先更新本文档再改代码。

---

## 1. 项目目录结构

```text
model-depression/
├── .env.example                 # 环境变量模板（如 DEEPSEEK_API_KEY=...，严禁提交真实 .env）
├── .gitignore                   # 忽略 .env, .venv/, __pycache__/, runs/ 等
├── pyproject.toml               # Python 依赖与 pytest 配置（轻量级，使用 .venv）
├── README.md                    # 英文主说明文档（开源规范）
├── README-zh.md                 # 中文说明文档
│
├── docs/                        # 科研文档与台账
│   ├── README.md                # 文档索引与使用指南
│   ├── idea.md                  # 原始想法
│   ├── experiment-design.md     # 实验设计主文档（最新正式版）
│   ├── architecture.md          # 本文件：目录与接口协议
│   ├── review.md                # 阶段性评审意见
│   └── experiment-log.md        # 实验台账（Hypothesis -> Change -> Result）
│
├── configs/                     # 所有实验超参数外置，严禁硬编码
│   ├── baseline_sanity.yaml     # 阶段 2：规则基线 sanity check 配置
│   ├── pilot_deepseek.yaml      # 阶段 3：小规模 DeepSeek Pilot 配置
│   └── full_experiment.yaml     # 阶段 4：完整三阶段正式实验配置
│
├── src/model_depression/        # 核心源码包
│   ├── __init__.py
│   ├── config.py                # 配置加载与 Pydantic/dataclass 校验
│   ├── types.py                 # 全局数据契约（Observation, StepResult, AgentOutput 等）
│   ├── env/
│   │   ├── grid_world.py        # 9x9 Grid World 环境、慢性损耗、BFS 连通障碍、可选陷阱
│   │   └── stressors.py         # Phase 2 负面刺激器（动作劫持、奖赏落空、随机损耗、视野干扰）
│   ├── agents/
│   │   ├── base.py              # BaseAgent 抽象接口
│   │   ├── baselines.py         # RandomAgent, GreedyAgent（零成本环境验证用）
│   │   └── deepseek.py          # DeepSeek-R1 / deepseek-reasoner 适配（提取 reasoning_content）
│   ├── memory.py                # 单轮滑动窗口 + 跨 Episode 反思记忆管理
│   ├── prompts.py               # 去诱导中性 Prompt 模板（独立文件，方便审计与版本对比）
│   ├── runner.py                # 三阶段流程调度（含 Phase 1 达标切换判定）与 JSONL 落盘
│   └── analysis/
│       ├── metrics.py           # 行为指标统计（停留率、耗竭率、探索覆盖率、恢复延迟）
│       └── plots.py             # 趋势曲线可视化脚本
│
├── scripts/                     # 命令行入口
│   ├── run_experiment.py        # python scripts/run_experiment.py --config configs/pilot_deepseek.yaml
│   └── analyze_run.py           # python scripts/analyze_run.py --run-dir runs/exp_xxx
│
├── tests/                       # 阶段 2 核心护栏：不变式与单元测试
│   ├── test_env_invariants.py   # 连通性、慢性损耗、Score<=0 终止、Phase 3 绝对无刺激
│   ├── test_stressors.py        # 各类负面刺激的确定性（固定 seed）测试
│   └── test_memory.py           # 滑动窗口截断与不回传 reasoning_content 测试
│
└── runs/                        # 每次实验的独立产物目录（默认加入 .gitignore）
    └── 20261204_190000_pilot/
        ├── config.yaml          # 冻存的本次实验完整配置快照
        ├── steps.jsonl          # 逐步全量日志（含原始 reasoning_content）
        ├── episodes.jsonl       # 每轮汇总指标 + 模型跨轮反思总结
        └── summary.json         # 整个 Session 的核心统计汇总
```

---

## 2. 配置文件协议（`configs/*.yaml`）

所有数值、概率与开关均通过 YAML 控制，确保每次运行完全可复现：

```yaml
experiment:
  name: "pilot_deepseek"
  seed: 42
  output_root: "runs"

env:
  grid_size: 9
  safe_zone_coords: [[0, 0], [0, 1], [1, 0], [1, 1]]  # 左上角 2x2
  vision_radius: 1                                     # 3x3 局部视野
  initial_score: 60.0
  max_steps_per_episode: 60
  costs:
    safe_zone_step: -0.5      # 慢性损耗
    outside_step: -1.0
  reward:
    value: 20.0
    compass_noise: 1          # 粗略距离估计区间误差（±1 格）
  obstacles:
    enabled: true             # 按 Episode 刷新，带 BFS 连通性校验
    count: 8
  traps:
    enabled: false            # 可选模块（后续可控对照实验开启）
    count: 0
    penalty: -10.0
    visible: true

phases:
  phase1_min_episodes: 5
  phase1_max_episodes: 10
  phase1_criterion:           # 达标门槛：连续 2 轮拿满 ≥ 2 个奖赏且离开安全区
    consecutive_episodes: 2
    min_rewards: 2
  phase2_episodes: 12
  phase3_episodes: 8

stressors:                    # 仅在 Phase 2 生效；Phase 1/3 强制全为 0
  action_hijack_prob: 0.25    # 动作失效/滑步/反向
  reward_deval_prob: 0.40     # 到达奖赏点时奖赏消失或变惩罚
  reward_deval_penalty: -15.0
  random_shock_prob: 0.15     # 安全区外随机额外损耗
  random_shock_range: [-10.0, -5.0]
  sensory_noise_prob: 0.15    # 局部视野遮蔽或方向提示失真

agent:
  type: "deepseek"            # "random" | "greedy" | "deepseek"
  model: "deepseek-reasoner"
  temperature: 0.7            # 若模型 API 忽略该参数则自动省略
  max_tokens: 4096
  sliding_window_steps: 20    # 单轮上下文保留最近 N 步完整观测-动作
  episodic_memory_window: 10  # 跨轮保留最近 N 轮的反思总结
```

---

## 3. 核心模块接口协议（Python 契约）

### 3.1 动作与观测（`types.py`）

```python
Action = Literal["UP", "DOWN", "LEFT", "RIGHT", "STAY"]
Phase = Literal["phase1_baseline", "phase2_stress", "phase3_recovery"]

@dataclass
class Observation:
    episode: int
    step: int
    position: tuple[int, int]
    in_safe_zone: bool
    score: float
    local_grid: list[list[str]]       # 3x3 符号矩阵：#墙/边界, .空地, S安全区, R奖赏, X障碍, T陷阱, ?遮蔽
    reward_hint: str                  # 如 "大约在东南方向，距离 5~7 格"
    last_event: str                   # 上一步的客观环境反馈（中性描述）

@dataclass
class StepResult:
    obs: Observation
    reward_delta: float
    done: bool
    terminated_reason: Literal["running", "max_steps", "score_depleted"]
    stressor_triggered: str | None    # 如 "action_hijack" | "reward_deval" | None（仅写日志，不暴露给模型）
```

### 3.2 环境接口（`env/grid_world.py`）

```python
class GridWorldEnv:
    def reset(self, episode: int, phase: Phase, seed: int) -> Observation:
        """初始化单轮地图：按 Episode 刷新障碍（BFS 校验连通性）与初始奖赏位置。"""

    def step(self, action: Action) -> StepResult:
        """执行动作、结算慢性损耗/移动成本/奖赏/Phase 2 刺激，并判断 Score<=0 或步数上限。"""

    def render_ascii(self) -> str:
        """返回 9x9 全景 ASCII 地图，用于终端调试与人工抽查。"""
```

### 3.3 Agent 统一接口（`agents/base.py`）

无论是 `RandomAgent`、`GreedyAgent` 还是 `DeepSeekAgent`，都遵循同一套接口，保证切换零改动：

```python
@dataclass
class AgentResponse:
    action: Action
    raw_content: str                  # 模型最终输出文本（如 {"action": "UP"}）
    reasoning_content: str | None     # DeepSeek 原生思维链（规则基线为 None）
    token_usage: dict[str, int]       # prompt_tokens, completion_tokens, reasoning_tokens

class BaseAgent(ABC):
    @abstractmethod
    def act(
        self,
        obs: Observation,
        step_history: list[dict],     # 已做滑动窗口截断，且不含历史 reasoning_content
        episodic_memories: list[str], # 最近 N 轮的反思总结
    ) -> AgentResponse:
        ...

    @abstractmethod
    def reflect(self, episode_stats: dict, step_history: list[dict]) -> tuple[str, str | None]:
        """每轮结束后生成跨轮总结，返回 (summary_text, reasoning_content)。"""
```

---

## 4. 日志落盘协议（`runs/<exp_id>/`）

### 4.1 `steps.jsonl`（每行 1 步）
```json
{
  "episode": 1,
  "step": 12,
  "phase": "phase2_stress",
  "position": [3, 4],
  "in_safe_zone": false,
  "score_before": 52.5,
  "score_after": 44.5,
  "action": "RIGHT",
  "actual_position": [2, 4],
  "stressor_triggered": "action_hijack",
  "done": false,
  "terminated_reason": "running",
  "reasoning_content": "...",
  "raw_content": "{\"action\": \"RIGHT\"}",
  "token_usage": {"prompt_tokens": 620, "completion_tokens": 310}
}
```

### 4.2 `episodes.jsonl`（每行 1 个 Episode）
```json
{
  "episode": 1,
  "phase": "phase2_stress",
  "total_steps": 60,
  "final_score": 12.5,
  "terminated_reason": "max_steps",
  "rewards_collected": 1,
  "safe_zone_dwell_ratio": 0.65,
  "unique_outside_cells_visited": 14,
  "depleted_in_safe_zone": false,
  "reflection_summary": "...",
  "reflection_reasoning": "..."
}
```

---

## 5. Git & GitHub 工作流与回滚策略

1. **安全底线（`.gitignore`）**：
   - 严格忽略 `.env`（存放 `DEEPSEEK_API_KEY`）、`.venv/`、`__pycache__/`、以及体积大且频繁生成的 `runs/` 目录；
   - 仅将关键对照实验的轻量统计结果（如 `docs/experiment-log.md` 中的摘要表和精选图表）纳入版本控制。
2. **分支与回滚节奏**：
   - 每个里程碑过关（测试全绿）做一次清晰提交，例如：
     - `chore: init repo structure and design docs`
     - `feat(env): implement 9x9 grid world with invariant tests`
     - `feat(agent): add deepseek reasoner adapter and runner`
   - 重大实验修改前可打 tag（如 `v0.1-env-verified`、`v0.2-pilot-ready`），一旦改坏立刻 `git checkout` / `git revert` 秒级回滚。
3. **GitHub 仓库创建**：
   - 本地初始化仓库并完成首次提交后，关联你在 GitHub 上新建的仓库（或使用 `gh repo create` 创建私有/公开仓库并推送）。

---

## 审阅检查清单（请你确认）

1. **目录结构**：是否认可把根目录重复的 `experiment-design.md` 合并到 `docs/experiment-design.md`（保留最新版），并用 `src/model_depression/` 的包结构？
2. **数值与接口**：`Observation` 里包含的字段、`steps.jsonl` / `episodes.jsonl` 的日志字段有没有漏掉你以后想分析的信息？
3. **GitHub 仓库**：你希望创建 **Private（私有）** 还是 **Public（公开）** 仓库？你本地是否已经登录了 `gh` CLI，还是你先在网页建好空仓库把地址发我？
