from __future__ import annotations

from pathlib import Path
from typing import Iterable, List

import numpy as np
import torch


def export_point_cloud_obj(points: np.ndarray, out_path: str | Path) -> None:
    """Write a point cloud as an OBJ containing vertex records only."""
    out_file = Path(out_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    with out_file.open("w", encoding="utf-8") as f:
        f.write("# point cloud\n")
        for x, y, z in points:
            f.write(f"v {x:.8f} {y:.8f} {z:.8f}\n")


@torch.no_grad()
def linear_interpolate_embeddings(
    model: torch.nn.Module,
    z_start: torch.Tensor | np.ndarray | Iterable[float],
    z_end: torch.Tensor | np.ndarray | Iterable[float],
    steps: int,
    out_dir: str | Path,
    file_prefix: str = "interp",
    device: torch.device | None = None,
) -> List[Path]:
    """
    Linearly interpolate in latent space and export decoded frames as OBJ point clouds.
    """
    if steps < 2:
        raise ValueError("steps must be >= 2")

    model.eval()

    if device is None:
        try:
            device = next(model.parameters()).device
        except StopIteration as exc:
            raise RuntimeError("Model has no parameters to infer device from.") from exc

    z0 = torch.as_tensor(z_start, dtype=torch.float32, device=device)
    z1 = torch.as_tensor(z_end, dtype=torch.float32, device=device)

    if z0.ndim != 1 or z1.ndim != 1:
        raise ValueError("z_start and z_end must be 1D latent vectors")
    if z0.shape != z1.shape:
        raise ValueError("z_start and z_end must have same dimensionality")

    alphas = torch.linspace(0.0, 1.0, steps=steps, device=device)
    z_batch = torch.stack([(1.0 - a) * z0 + a * z1 for a in alphas], dim=0)

    if not hasattr(model, "decode"):
        raise AttributeError("Model must provide a decode(z) method.")

    decoded = model.decode(z_batch).detach().cpu().numpy()

    out_dir_path = Path(out_dir)
    out_dir_path.mkdir(parents=True, exist_ok=True)

    frame_paths: List[Path] = []
    for i, frame_points in enumerate(decoded):
        frame_path = out_dir_path / f"{file_prefix}_{i:03d}.obj"
        export_point_cloud_obj(frame_points, frame_path)
        frame_paths.append(frame_path)

    return frame_paths
