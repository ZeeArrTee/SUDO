"""Task 2: Week 6 predictive disengagement model for OULAD.

Run from the task 2 directory:
  python task2_disengagement.py --data-dir ../data --output-dir outputs
"""

from __future__ import annotations

import argparse
from pathlib import Path

from src.features import build_week6_modeling_dataset
from src.modeling import train_and_evaluate
from src.reporting import write_outputs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="../data", type=Path)
    parser.add_argument("--output-dir", default="outputs", type=Path)
    parser.add_argument("--chunksize", default=1_000_000, type=int)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    modeling_dataset = build_week6_modeling_dataset(args.data_dir, chunksize=args.chunksize)
    results = train_and_evaluate(modeling_dataset)
    write_outputs(modeling_dataset, results, args.output_dir)

    print(f"Wrote Week 6 modeling dataset: {args.output_dir / 'task2_week6_modeling_dataset.csv'}")
    print(f"Wrote metrics: {args.output_dir / 'task2_metrics.csv'}")
    print(f"Wrote report: {args.output_dir / 'TASK2_MODEL_REPORT.md'}")


if __name__ == "__main__":
    main()
