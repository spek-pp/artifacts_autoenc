from __future__ import annotations

from typing import Dict

import torch


def _min_sq_distances(source: torch.Tensor, target: torch.Tensor, chunk_size: int | None = None) -> torch.Tensor:
    """Return per-point minimum squared distance from source -> target."""
    if chunk_size is None or chunk_size <= 0 or chunk_size >= source.shape[1]:
        dist = torch.cdist(source, target, p=2) ** 2
        return dist.min(dim=2).values

    mins = []
    for start in range(0, source.shape[1], chunk_size):
        end = min(start + chunk_size, source.shape[1])
        dist = torch.cdist(source[:, start:end], target, p=2) ** 2
        mins.append(dist.min(dim=2).values)
    return torch.cat(mins, dim=1)


def chamfer_distance(
    points_a: torch.Tensor,
    points_b: torch.Tensor,
    chunk_size: int | None = 1024,
    reduction: str = "mean",
) -> torch.Tensor:
    """
    Symmetric Chamfer distance for point clouds.

    Args:
        points_a: [B, N, 3]
        points_b: [B, M, 3]
    """
    if points_a.ndim != 3 or points_b.ndim != 3:
        raise ValueError("points_a and points_b must be rank-3 tensors")

    a_to_b = _min_sq_distances(points_a, points_b, chunk_size=chunk_size)
    b_to_a = _min_sq_distances(points_b, points_a, chunk_size=chunk_size)
    per_item = a_to_b.mean(dim=1) + b_to_a.mean(dim=1)

    if reduction == "mean":
        return per_item.mean()
    if reduction == "sum":
        return per_item.sum()
    if reduction == "none":
        return per_item
    raise ValueError(f"Unsupported reduction: {reduction}")


def kl_divergence(mu: torch.Tensor, logvar: torch.Tensor, reduction: str = "mean") -> torch.Tensor:
    """KL(q(z|x) || N(0, I)) for diagonal Gaussians."""
    kl = -0.5 * (1.0 + logvar - mu.pow(2) - logvar.exp()).sum(dim=1)

    if reduction == "mean":
        return kl.mean()
    if reduction == "sum":
        return kl.sum()
    if reduction == "none":
        return kl
    raise ValueError(f"Unsupported reduction: {reduction}")


def vae_loss(
    recon_points: torch.Tensor,
    target_points: torch.Tensor,
    mu: torch.Tensor,
    logvar: torch.Tensor,
    beta: float,
    chamfer_chunk_size: int | None = 1024,
) -> Dict[str, torch.Tensor]:
    recon = chamfer_distance(recon_points, target_points, chunk_size=chamfer_chunk_size, reduction="mean")
    kl = kl_divergence(mu, logvar, reduction="mean")
    total = recon + float(beta) * kl
    return {
        "total": total,
        "recon": recon,
        "kl": kl,
    }
