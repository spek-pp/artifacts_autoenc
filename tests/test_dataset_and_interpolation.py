from pathlib import Path

import trimesh

from morphospace_vae.data.stl_dataset import STLPointCloudDataset
from morphospace_vae.models import PointNetFoldingVAE
from morphospace_vae.utils.interpolate import linear_interpolate_embeddings


def test_stl_dataset_sampling(tmp_path: Path) -> None:
    mesh = trimesh.creation.icosphere(subdivisions=1, radius=1.0)
    stl_path = tmp_path / "shape.stl"
    mesh.export(stl_path)

    ds = STLPointCloudDataset(root_dir=tmp_path, num_points=128, train=True, jitter_std=0.001)
    sample = ds[0]

    assert sample["points"].shape == (128, 3)
    assert sample["path"].endswith("shape.stl")


def test_stl_dataset_disk_cache_reuses_points(tmp_path: Path) -> None:
    mesh = trimesh.creation.icosphere(subdivisions=1, radius=1.0)
    stl_path = tmp_path / "shape.stl"
    mesh.export(stl_path)

    cache_dir = tmp_path / "cache"
    ds = STLPointCloudDataset(
        root_dir=tmp_path,
        num_points=128,
        train=False,
        cache_dir=cache_dir,
    )

    first = ds[0]["points"].clone()
    second = ds[0]["points"].clone()
    assert (first == second).all()

    cached_files = list(cache_dir.rglob("*.npy"))
    assert len(cached_files) == 1


def test_interpolation_exports_obj_frames(tmp_path: Path) -> None:
    model = PointNetFoldingVAE(latent_dim=8, num_points=64)

    z_a = [0.0] * 8
    z_b = [1.0] * 8

    out_dir = tmp_path / "frames"
    frame_paths = linear_interpolate_embeddings(
        model=model,
        z_start=z_a,
        z_end=z_b,
        steps=5,
        out_dir=out_dir,
        file_prefix="morph",
    )

    assert len(frame_paths) == 5
    for frame in frame_paths:
        assert frame.exists()
        content = frame.read_text(encoding="utf-8")
        assert "\nv " in "\n" + content
