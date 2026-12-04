"""CLI entry point for running experiments."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from model_depression.config import load_config
from model_depression.runner import ExperimentRunner


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a Model Depression experiment.")
    parser.add_argument("--config", type=Path, required=True, help="Path to YAML config.")
    parser.add_argument(
        "--agent",
        type=str,
        default=None,
        help="Optional override for agent.type (e.g. random, greedy, stay, deepseek).",
    )
    parser.add_argument("--quiet", action="store_true", help="Suppress per-episode logs.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.agent is not None:
        cfg.agent.type = args.agent

    runner = ExperimentRunner(cfg)
    summary = runner.run(verbose=not args.quiet)
    print("\n=== Experiment Summary ===")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
