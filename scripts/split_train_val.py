#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from morphospace_vae.utils.splitter import split_train_to_val


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Randomly split STL files by moving a subset from train directory into val directory."
    )
    parser.add_argument("--train-dir", type=str, default="data/synthetic/train")
    parser.add_argument("--val-dir", type=str, default="data/synthetic/val")
    split_group = parser.add_mutually_exclusive_group(required=True)
    split_group.add_argument(
        "--val-ratio",
        type=float,
        default=None,
        help="Fraction of train files to move into val.",
    )
    split_group.add_argument(
        "--val-count",
        type=int,
        default=None,
        help="Exact number of train files to move into val.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--non-recursive", action="store_true", help="Only inspect top-level train directory.")
    parser.add_argument("--dry-run", action="store_true", help="Show counts without moving files.")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite an existing destination file in val directory.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = split_train_to_val(
        train_dir=args.train_dir,
        val_dir=args.val_dir,
        val_ratio=args.val_ratio,
        val_count=args.val_count,
        seed=args.seed,
        recursive=not args.non_recursive,
        dry_run=args.dry_run,
        overwrite=args.overwrite,
    )

    mode = "DRY-RUN" if args.dry_run else "APPLIED"
    split_desc = f"val_count={args.val_count}" if args.val_count is not None else f"val_ratio={args.val_ratio:.4f}"
    print(
        f"[{mode}] total={summary.total_found} moved_to_val={summary.moved_to_val} "
        f"remaining_train={summary.remaining_train} {split_desc} effective_ratio={summary.val_ratio:.4f} seed={summary.seed}"
    )


if __name__ == "__main__":
    main()
