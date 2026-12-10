#!/usr/bin/env python3
"""Single entry point for every transformer-distillation experiment."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from distill.experiment import run_experiment  # noqa: E402


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""

    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--quick", action="store_true", help="run the small smoke-test configuration")
    mode.add_argument("--full", action="store_true", help="run the complete measured configuration")
    parser.add_argument(
        "--device",
        default="auto",
        choices=("auto", "cpu", "mps", "cuda"),
        help="device override; auto selects cuda, then mps, then cpu",
    )
    parser.add_argument("--log-level", default="INFO", choices=("DEBUG", "INFO", "WARNING", "ERROR"))
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=None,
        help="artifact directory override (defaults to results/; useful for isolated smoke tests)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Run the experiment suite and return a process exit status."""

    args = parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    for noisy_logger in ("httpx", "httpx2", "huggingface_hub", "datasets"):
        logging.getLogger(noisy_logger).setLevel(logging.WARNING)
    mode = "quick" if args.quick else "full"
    run_experiment(root=ROOT, mode=mode, device_override=args.device, results_dir=args.results_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
