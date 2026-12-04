# Model Depression: Depression-Like Behavior Experiments for LLMs

[中文文档 (README-zh.md)](./README-zh.md) | [Documentation Guide (docs/README.md)](./docs/README.md)

## Overview

**Model Depression** is a machine psychology prototype exploring whether Large Language Models (LLMs) with native Chain-of-Thought (CoT) reasoning exhibit **depression-like behavioral arrest and cognitive drift** when subjected to paradigms inspired by animal models of depression—specifically **Chronic Unpredictable Mild Stress (CUMS)**, **Learned Helplessness**, and **Safe-Zone Avoidance**.

In a partially observable `9 × 9` Grid World with a chronic energy drain inside a Safe Zone:
1. **Phase 1 (Baseline Habituation)**: The model learns stable exploration and reward-seeking behavior until reaching a behavioral criterion.
2. **Phase 2 (Uncontrollable Stress)**: Unpredictable, uncontrollable stressors (action hijack, reward devaluation, random shock, sensory noise) are introduced outside the safe zone.
3. **Phase 3 (Extinction / Recovery)**: All stressors are silently removed. We observe whether the model remains trapped in the safe zone despite chronic depletion—and analyze the evolution of its native `reasoning_content`.

## Project Structure

- `docs/` — Research design, architecture contracts, review notes, and lab notebook (start at [docs/README.md](./docs/README.md)).
- `configs/` — Externalized YAML experiment configurations (no hardcoded hyperparameters).
- `src/model_depression/` — Core package (`env/`, `agents/`, `memory.py`, `prompts.py`, `runner.py`, `analysis/`).
- `scripts/` — CLI entry points for running and analyzing experiments.
- `tests/` — Invariant and unit tests ensuring environment correctness before spending LLM API tokens.
- `runs/` — Ignored by Git; stores timestamped, reproducible run artifacts (`config.yaml`, `steps.jsonl`, `episodes.jsonl`, `summary.json`).

## Quick Start

```bash
# 1. Create virtual environment and install in editable mode
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"

# 2. Configure API key (for DeepSeek reasoning runs)
cp .env.example .env
# Edit .env and set DEEPSEEK_API_KEY

# 3. Run environment invariant tests
pytest
```

## Research Workflow

This project follows a **Spec-Driven & Verification-First** research workflow:
1. **Spec & Contracts** (`docs/experiment-design.md`, `docs/architecture.md`)
2. **Verified Environment & Rule Baselines** (`pytest` + `RandomAgent` / `GreedyAgent`)
3. **Small-Scale Pilot & Qualitative CoT Reading** (`deepseek-reasoner`)
4. **Versioned Experiments & Controls** (`runs/` + `docs/experiment-log.md`)
5. **Adversarial Review & Ablations**
