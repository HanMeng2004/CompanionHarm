from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Reproduce primary metrics and agreement-stratified statistics."
    )
    parser.add_argument("--quick", action="store_true", help="Use 100 resamples for CI smoke testing.")
    return parser.parse_args()


def run(command: list[str]) -> None:
    print("+", " ".join(command), flush=True)
    subprocess.run(command, check=True)


def main() -> None:
    args = parse_args()
    script_dir = Path(__file__).resolve().parent
    run([sys.executable, str(script_dir / "summarize_predictions.py")])
    bootstrap = "100" if args.quick else "2000"
    permutation = "100" if args.quick else "5000"
    run(
        [
            sys.executable,
            str(script_dir / "analyze_agreement.py"),
            "--bootstrap-replicates",
            bootstrap,
            "--permutation-replicates",
            permutation,
        ]
    )


if __name__ == "__main__":
    main()
