# 大语言模型抑郁样行为实验（Model Depression）

[English README](./README.md) | [文档导航与使用指南 (docs/README.md)](./docs/README.md)

## 项目简介

本项目是一个**机器心理学（Machine Psychology）**实验原型，将神经科学与动物行为学中经典的抑郁造模范式——**慢性不可预测应激（CUMS）+ 习得性无助（Learned Helplessness）+ 安全区测试**——迁移至大语言模型（首选原生推理模型 `deepseek-reasoner`），同时观测其**外显行为停滞**与**原生思维链（`reasoning_content`）内部状态演变**。

在 `9 × 9` 局部可观测 Grid World（`3 × 3` 视野 + 粗略奖赏方向提示 + 安全区慢性损耗）中，实验分为三个阶段：
1. **Phase 1（基线习惯化）**：稳定规则下运行至满足行为达标门槛，建立稳定的探索-获取行为。
2. **Phase 2（应激诱导期）**：安全区外施加随机、不可控的负面刺激（动作劫持、奖赏落空、突发性损耗、视野干扰）。
3. **Phase 3（消退恢复期）**：静默撤去所有负面刺激，观测模型是否仍停滞在安全区内直至分数耗竭，以及其原生思维链中的控制感、动机与负性泛化变化。

## 目录概览

- `docs/` — 研究设计、架构契约、评审记录与实验台账（请先阅读 [docs/README.md](./docs/README.md)）。
- `configs/` — 外置 YAML 实验配置文件。
- `src/model_depression/` — 核心源码（环境、刺激器、Agent、记忆管理、中性 Prompt、运行器与分析脚本）。
- `scripts/` — 实验运行与分析的命令行入口。
- `tests/` — 环境不变式与单元测试（先确保环境无静默 Bug，再调用 LLM API）。
- `runs/` — 每次实验的独立产物目录（默认被 `.gitignore` 忽略）。

## 快速开始

```powershell
# 1. 创建并激活虚拟环境
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"

# 2. 配置环境变量（运行 DeepSeek 实验时）
Copy-Item .env.example .env
# 编辑 .env 填入 DEEPSEEK_API_KEY

# 3. 运行测试套件
pytest
```
