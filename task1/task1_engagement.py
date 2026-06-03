"""Task 1: Behavioral scoring framework for OULAD.

Run from the task1 directory:
  python task1_engagement.py --data-dir ../data --output-dir outputs
"""

from __future__ import annotations

import argparse
from pathlib import Path

from src.features import build_weekly_features
from src.reporting import write_outputs
from src.scoring import score_weekly_engagement


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="../data", type=Path)
    parser.add_argument("--output-dir", default="outputs", type=Path)
    parser.add_argument("--chunksize", default=1_000_000, type=int)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    features = build_weekly_features(args.data_dir, chunksize=args.chunksize)
    scored = score_weekly_engagement(features)
    write_outputs(scored, args.output_dir)

    print(f"Wrote weekly scores: {args.output_dir / 'task1_weekly_engagement_scores.csv'}")
    print(f"Wrote feature rationale: {args.output_dir / 'task1_feature_rationale.csv'}")
    print(f"Wrote archetype trajectories: {args.output_dir / 'task1_archetype_trajectories.csv'}")


if __name__ == "__main__":
    main()
