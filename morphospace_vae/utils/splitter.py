from __future__ import annotations

import random
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import List


@dataclass
class SplitSummary:
    total_found: int
    moved_to_val: int
    remaining_train: int
    val_ratio: float
    seed: int


def list_stl_files(root: str | Path, recursive: bool = True) -> List[Path]:
    root_path = Path(root)
    if not root_path.exists():
        raise FileNotFoundError(f"Directory not found: {root_path}")

    if recursive:
        files = [p for p in root_path.rglob("*.stl") if p.is_file()]
    else:
        files = [p for p in root_path.glob("*.stl") if p.is_file()]

    return sorted(files)


def _compute_num_val(total: int, val_ratio: float) -> int:
    if total <= 0:
        return 0

    target = int(round(total * val_ratio))
    if val_ratio > 0 and target == 0:
        target = 1

    # Keep at least one training sample when possible.
    if total > 1 and target >= total:
        target = total - 1

    return max(0, target)


def _compute_num_val_from_count(total: int, val_count: int) -> int:
    if val_count < 0:
        raise ValueError("val_count must be >= 0.")
    if total <= 0:
        return 0

    target = int(val_count)

    # Keep at least one training sample when possible.
    if total > 1 and target >= total:
        target = total - 1

    return max(0, target)


def split_train_to_val(
    train_dir: str | Path,
    val_dir: str | Path,
    val_ratio: float | None = None,
    val_count: int | None = None,
    seed: int = 42,
    recursive: bool = True,
    dry_run: bool = False,
    overwrite: bool = False,
) -> SplitSummary:
    """
    Randomly move a subset of train STL files into val directory.

    - Files not selected remain in train directory.
    - Relative subdirectory structure is preserved in val directory.
    """
    if (val_ratio is None) == (val_count is None):
        raise ValueError("Provide exactly one of val_ratio or val_count.")
    if val_ratio is not None and not (0.0 < val_ratio < 1.0):
        raise ValueError("val_ratio must be in (0, 1).")

    train_root = Path(train_dir)
    val_root = Path(val_dir)
    files = list_stl_files(train_root, recursive=recursive)

    total = len(files)
    if val_count is not None:
        num_val = _compute_num_val_from_count(total, val_count)
        effective_ratio = float(num_val) / float(total) if total > 0 else 0.0
    else:
        assert val_ratio is not None
        num_val = _compute_num_val(total, val_ratio)
        effective_ratio = val_ratio

    if num_val == 0:
        return SplitSummary(
            total_found=total,
            moved_to_val=0,
            remaining_train=total,
            val_ratio=effective_ratio,
            seed=seed,
        )

    rng = random.Random(seed)
    selected = rng.sample(files, k=num_val)

    if not dry_run:
        for src in selected:
            rel = src.relative_to(train_root)
            dst = val_root / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            if dst.exists() and not overwrite:
                raise FileExistsError(
                    f"Destination already exists: {dst}. Use overwrite=True to replace."
                )
            if dst.exists() and overwrite:
                dst.unlink()
            shutil.move(str(src), str(dst))

    return SplitSummary(
        total_found=total,
        moved_to_val=num_val,
        remaining_train=total - num_val,
        val_ratio=effective_ratio,
        seed=seed,
    )
