from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from docextract.dataset import build_dataset  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the DocExtract resume dataset.")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data" / "processed")
    parser.add_argument("--n-examples", type=int, default=1800)
    parser.add_argument("--seed", type=int, default=13)
    args = parser.parse_args()

    splits = build_dataset(args.output_dir, n_examples=args.n_examples, seed=args.seed)
    print(f"Wrote dataset to {args.output_dir}")
    for split, count in splits.items():
        print(f"{split}: {count}")


if __name__ == "__main__":
    main()
