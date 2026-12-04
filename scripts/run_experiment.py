"""CLI entry point for running experiments."""

from __future__ import annotations

import argparse
from pathlib import Path

from model_depression.config import load_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a Model Depression experiment.")
    parser.add_argument("--config", type=Path, required=True, help="Path to YAML config.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    print(f"Loaded config '{cfg.experiment.name}' (agent={cfg.agent.type}, seed={cfg.experiment.seed}).")
    print("Runner execution will be enabled in Stage 2.")


if __name__ == "__main__":
    main()
