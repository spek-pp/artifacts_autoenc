from pathlib import Path

from morphospace_vae.utils.splitter import split_train_to_val


def _make_stl_stub(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("solid stub\nendsolid stub\n", encoding="utf-8")


def test_split_train_to_val_moves_random_subset(tmp_path: Path) -> None:
    train = tmp_path / "train"
    val = tmp_path / "val"

    for i in range(10):
        _make_stl_stub(train / f"shape_{i}.stl")

    summary = split_train_to_val(train_dir=train, val_dir=val, val_ratio=0.2, seed=7)
    assert summary.total_found == 10
    assert summary.moved_to_val == 2
    assert summary.remaining_train == 8

    train_files = sorted(train.rglob("*.stl"))
    val_files = sorted(val.rglob("*.stl"))
    assert len(train_files) == 8
    assert len(val_files) == 2


def test_split_train_to_val_dry_run_keeps_files(tmp_path: Path) -> None:
    train = tmp_path / "train"
    val = tmp_path / "val"

    for i in range(5):
        _make_stl_stub(train / "nested" / f"shape_{i}.stl")

    summary = split_train_to_val(
        train_dir=train,
        val_dir=val,
        val_ratio=0.4,
        seed=123,
        dry_run=True,
    )
    assert summary.total_found == 5
    assert summary.moved_to_val == 2
    assert summary.remaining_train == 3
    assert len(list(train.rglob("*.stl"))) == 5
    assert len(list(val.rglob("*.stl"))) == 0


def test_split_train_to_val_with_explicit_count(tmp_path: Path) -> None:
    train = tmp_path / "train"
    val = tmp_path / "val"

    for i in range(12):
        _make_stl_stub(train / f"shape_{i}.stl")

    summary = split_train_to_val(
        train_dir=train,
        val_dir=val,
        val_count=3,
        seed=11,
    )
    assert summary.total_found == 12
    assert summary.moved_to_val == 3
    assert summary.remaining_train == 9
    assert len(list(train.rglob("*.stl"))) == 9
    assert len(list(val.rglob("*.stl"))) == 3
