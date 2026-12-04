"""CLI entry point for analyzing a completed experiment run."""

from __future__ import annotations

import argparse
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze a Model Depression run directory.")
    parser.add_argument("--run-dir", type=Path, required=True, help="Path to runs/<exp_id>.")
    args = parser.parse_args()
    print(f"Analysis for {args.run_dir} will be enabled in Stage 4.")


if __name__ == "__main__":
    main()
