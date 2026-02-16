from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha1
from pathlib import Path
from typing import Dict, Iterable, List, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.multioutput import MultiOutputRegressor
from sklearn.metrics import r2_score
from sklearn.neighbors import NearestNeighbors
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from morphospace_vae.data import STLPointCloudDataset
from morphospace_vae.losses import chamfer_distance
from morphospace_vae.models import PointNetFoldingVAE
from morphospace_vae.utils import linear_interpolate_embeddings, resolve_device, seed_worker


@dataclass
class DatasetEvalResult:
    errors_df: pd.DataFrame
    embeddings_df: pd.DataFrame
    cloud_pairs: Dict[str, tuple[np.ndarray, np.ndarray]]


def _relative_or_name(path: str, root: Path) -> str:
    p = Path(path)
    try:
        return str(p.resolve().relative_to(root.resolve()))
    except Exception:
        return p.name


def normalize_key(value: object) -> str:
    s = str(value)
    p = Path(s)
    if p.suffix:
        return p.stem
    return p.name


def infer_empirical_group(artifact_path: str) -> str:
    parts = Path(artifact_path).parts
    if len(parts) >= 2:
        return parts[0]
    return "ungrouped"


def add_empirical_group_column(df: pd.DataFrame, path_col: str = "artifact_path") -> pd.DataFrame:
    out = df.copy()
    out["empirical_group"] = out[path_col].map(infer_empirical_group)
    return out


def load_model_from_checkpoint(
    checkpoint_path: str | Path,
    device: torch.device,
    num_points_override: int | None = None,
) -> PointNetFoldingVAE:
    ckpt = torch.load(checkpoint_path, map_location=device)
    model_config = ckpt.get("model_config")
    if model_config is None:
        args = ckpt.get("args", {})
        model_config = {
            "latent_dim": int(args.get("latent_dim", 64)),
            "num_points": int(args.get("num_points", 2048)),
            "encoder_channels": tuple(args.get("encoder_channels", [64, 128, 256, 512])),
            "decoder_hidden_dims": tuple(args.get("decoder_hidden_dims", [512, 512, 256])),
            "use_bn": not bool(args.get("disable_bn", False)),
            "dropout": float(args.get("dropout", 0.1)),
        }

    if num_points_override is not None:
        model_config["num_points"] = int(num_points_override)

    model = PointNetFoldingVAE(**model_config).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model


def build_dataset_loader(
    data_dir: str | Path,
    num_points: int,
    batch_size: int,
    num_workers: int,
    device: torch.device,
    center: bool,
    unit_sphere_norm: bool,
    cache_dir: str | Path | None,
) -> tuple[STLPointCloudDataset, DataLoader]:
    dataset = STLPointCloudDataset(
        root_dir=data_dir,
        num_points=num_points,
        train=False,
        jitter_std=0.0,
        center=center,
        unit_sphere_norm=unit_sphere_norm,
        cache_dir=cache_dir,
    )
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
        worker_init_fn=seed_worker,
        persistent_workers=num_workers > 0,
    )
    return dataset, loader


@torch.no_grad()
def evaluate_dataset(
    model: PointNetFoldingVAE,
    loader: DataLoader,
    data_root: str | Path,
    device: torch.device,
    embedding_mode: str,
    chamfer_chunk_size: int,
    store_cloud_pairs: bool,
) -> DatasetEvalResult:
    root = Path(data_root)
    records: List[dict] = []
    all_embeddings: List[np.ndarray] = []
    cloud_pairs: Dict[str, tuple[np.ndarray, np.ndarray]] = {}

    for batch in tqdm(loader, desc=f"eval:{root.name}", leave=False):
        points = batch["points"].to(device, non_blocking=True)
        recon, mu, logvar, _ = model(points)

        if embedding_mode == "mu":
            z = mu
        elif embedding_mode == "sample":
            z = model.reparameterize(mu, logvar)
        else:
            raise ValueError(f"Unknown embedding_mode: {embedding_mode}")

        per_item_chamfer = chamfer_distance(
            recon,
            points,
            chunk_size=chamfer_chunk_size,
            reduction="none",
        )

        points_np = points.detach().cpu().numpy()
        recon_np = recon.detach().cpu().numpy()
        z_np = z.detach().cpu().numpy()

        for i, full_path in enumerate(batch["path"]):
            artifact_path = _relative_or_name(full_path, root)
            records.append(
                {
                    "artifact_path": artifact_path,
                    "chamfer": float(per_item_chamfer[i].detach().cpu().item()),
                }
            )
            all_embeddings.append(z_np[i])
            if store_cloud_pairs:
                cloud_pairs[artifact_path] = (points_np[i], recon_np[i])

    if not records:
        raise RuntimeError(f"No artifacts evaluated in {root}")

    errors_df = pd.DataFrame(records)
    embeddings = np.stack(all_embeddings, axis=0)
    emb_cols = [f"z{i}" for i in range(embeddings.shape[1])]
    embeddings_df = pd.DataFrame(embeddings, columns=emb_cols)
    embeddings_df.insert(0, "artifact_path", errors_df["artifact_path"].tolist())

    return DatasetEvalResult(
        errors_df=errors_df,
        embeddings_df=embeddings_df,
        cloud_pairs=cloud_pairs,
    )


def summarize_errors(errors_df: pd.DataFrame) -> dict:
    vals = errors_df["chamfer"].to_numpy(dtype=float)
    return {
        "count": int(vals.shape[0]),
        "chamfer_mean": float(np.mean(vals)),
        "chamfer_median": float(np.median(vals)),
        "chamfer_std": float(np.std(vals)),
        "chamfer_min": float(np.min(vals)),
        "chamfer_max": float(np.max(vals)),
    }


def select_reconstruction_examples(
    errors_df: pd.DataFrame,
    num_best: int,
    num_worst: int,
    num_random: int,
    seed: int,
) -> List[str]:
    if errors_df.empty:
        return []

    ordered = errors_df.sort_values("chamfer", ascending=True).reset_index(drop=True)
    best = ordered.head(max(0, num_best))["artifact_path"].tolist()
    worst = ordered.tail(max(0, num_worst))["artifact_path"].tolist()

    remaining = ordered[~ordered["artifact_path"].isin(set(best + worst))]
    rng = np.random.default_rng(seed)
    if num_random > 0 and len(remaining) > 0:
        n = min(num_random, len(remaining))
        random_sel = remaining.iloc[rng.choice(len(remaining), size=n, replace=False)]["artifact_path"].tolist()
    else:
        random_sel = []

    seen = set()
    out: List[str] = []
    for name in best + random_sel + worst:
        if name not in seen:
            out.append(name)
            seen.add(name)
    return out


def _downsample_points(points: np.ndarray, max_points: int, rng: np.random.Generator) -> np.ndarray:
    if points.shape[0] <= max_points:
        return points
    idx = rng.choice(points.shape[0], size=max_points, replace=False)
    return points[idx]


def _set_equal_3d_axes(ax: plt.Axes, points: np.ndarray) -> None:
    mins = points.min(axis=0)
    maxs = points.max(axis=0)
    center = (mins + maxs) / 2.0
    radius = (maxs - mins).max() / 2.0
    if radius <= 0:
        radius = 1.0
    ax.set_xlim(center[0] - radius, center[0] + radius)
    ax.set_ylim(center[1] - radius, center[1] + radius)
    ax.set_zlim(center[2] - radius, center[2] + radius)


def save_reconstruction_plot(
    input_points: np.ndarray,
    recon_points: np.ndarray,
    out_path: str | Path,
    title: str,
    max_points: int,
    seed: int,
) -> None:
    out_file = Path(out_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)
    input_ds = _downsample_points(input_points, max_points=max_points, rng=rng)
    recon_ds = _downsample_points(recon_points, max_points=max_points, rng=rng)

    fig = plt.figure(figsize=(10, 4))
    ax1 = fig.add_subplot(1, 2, 1, projection="3d")
    ax2 = fig.add_subplot(1, 2, 2, projection="3d")

    ax1.scatter(input_ds[:, 0], input_ds[:, 1], input_ds[:, 2], s=1, alpha=0.8)
    ax1.set_title("Input")
    _set_equal_3d_axes(ax1, input_ds)

    ax2.scatter(recon_ds[:, 0], recon_ds[:, 1], recon_ds[:, 2], s=1, alpha=0.8, color="tab:orange")
    ax2.set_title("Reconstruction")
    _set_equal_3d_axes(ax2, recon_ds)

    for ax in (ax1, ax2):
        ax.set_axis_off()

    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out_file, dpi=180)
    plt.close(fig)


def plot_error_histogram(
    errors_df: pd.DataFrame,
    out_path: str | Path,
    title: str,
    bins: int = 40,
) -> None:
    out_file = Path(out_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    vals = errors_df["chamfer"].to_numpy(dtype=float)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(vals, bins=bins, color="tab:blue", alpha=0.85)
    ax.set_title(title)
    ax.set_xlabel("Chamfer distance")
    ax.set_ylabel("Count")
    fig.tight_layout()
    fig.savefig(out_file, dpi=180)
    plt.close(fig)


def plot_error_distribution_comparison(
    synth_errors: pd.DataFrame,
    empirical_errors: pd.DataFrame,
    out_path: str | Path,
) -> None:
    out_file = Path(out_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    a = synth_errors["chamfer"].to_numpy(dtype=float)
    b = empirical_errors["chamfer"].to_numpy(dtype=float)

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(a, bins=35, alpha=0.6, label="Synthetic val")
    ax.hist(b, bins=35, alpha=0.6, label="Empirical")
    ax.set_title("Reconstruction Error Distribution")
    ax.set_xlabel("Chamfer distance")
    ax.set_ylabel("Count")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_file, dpi=180)
    plt.close(fig)


def plot_training_curves(metrics_csv: str | Path, out_path: str | Path) -> dict:
    df = pd.read_csv(metrics_csv)
    required = {"epoch", "train_total", "val_total", "train_recon", "val_recon", "train_kl", "val_kl", "beta"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"metrics.csv missing columns: {sorted(missing)}")

    best_idx = int(df["val_total"].idxmin())
    best_epoch = int(df.loc[best_idx, "epoch"])
    best_val_total = float(df.loc[best_idx, "val_total"])

    out_file = Path(out_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    ax00, ax01 = axes[0]
    ax10, ax11 = axes[1]

    ax00.plot(df["epoch"], df["train_total"], label="train_total")
    ax00.plot(df["epoch"], df["val_total"], label="val_total")
    ax00.axvline(best_epoch, color="tab:red", linestyle="--", alpha=0.7, label=f"best={best_epoch}")
    ax00.set_title("Total VAE Loss")
    ax00.legend()

    ax01.plot(df["epoch"], df["train_recon"], label="train_recon")
    ax01.plot(df["epoch"], df["val_recon"], label="val_recon")
    ax01.set_title("Reconstruction (Chamfer)")
    ax01.legend()

    ax10.plot(df["epoch"], df["train_kl"], label="train_kl")
    ax10.plot(df["epoch"], df["val_kl"], label="val_kl")
    ax10.set_title("KL Divergence")
    ax10.legend()

    ax11.plot(df["epoch"], df["beta"], label="beta", color="tab:green")
    ax11.set_title("KL Weight (beta)")
    ax11.legend()

    for ax in axes.ravel():
        ax.set_xlabel("Epoch")
        ax.grid(alpha=0.2)

    fig.tight_layout()
    fig.savefig(out_file, dpi=180)
    plt.close(fig)

    return {
        "best_epoch": best_epoch,
        "best_val_total": best_val_total,
        "num_epochs": int(df.shape[0]),
    }


def plot_latent_pca(
    embeddings_df: pd.DataFrame,
    out_path: str | Path,
    title: str,
    color_values: np.ndarray | None = None,
    color_label: str = "value",
) -> None:
    z_cols = [c for c in embeddings_df.columns if c.startswith("z")]
    z = embeddings_df[z_cols].to_numpy(dtype=float)

    pca = PCA(n_components=2)
    z2 = pca.fit_transform(z)

    out_file = Path(out_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(6, 5))
    if color_values is None:
        ax.scatter(z2[:, 0], z2[:, 1], s=12, alpha=0.8)
    else:
        sc = ax.scatter(z2[:, 0], z2[:, 1], s=12, alpha=0.9, c=color_values, cmap="viridis")
        cbar = fig.colorbar(sc, ax=ax)
        cbar.set_label(color_label)
    ax.set_title(title)
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(out_file, dpi=180)
    plt.close(fig)


def plot_latent_pca_comparison(
    synth_embeddings_df: pd.DataFrame,
    empirical_embeddings_df: pd.DataFrame,
    out_path: str | Path,
) -> None:
    z_cols = [c for c in synth_embeddings_df.columns if c.startswith("z")]
    z_s = synth_embeddings_df[z_cols].to_numpy(dtype=float)
    z_e = empirical_embeddings_df[z_cols].to_numpy(dtype=float)

    pca = PCA(n_components=2)
    z_join = np.concatenate([z_s, z_e], axis=0)
    z2 = pca.fit_transform(z_join)

    n_s = z_s.shape[0]
    z2_s = z2[:n_s]
    z2_e = z2[n_s:]

    out_file = Path(out_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.scatter(z2_s[:, 0], z2_s[:, 1], s=10, alpha=0.6, label="Synthetic val")
    ax.scatter(z2_e[:, 0], z2_e[:, 1], s=12, alpha=0.8, label="Empirical")
    ax.set_title("Latent PCA: Synthetic vs Empirical")
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.legend()
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(out_file, dpi=180)
    plt.close(fig)


def plot_latent_pca_comparison_by_group(
    synth_embeddings_df: pd.DataFrame,
    empirical_embeddings_df: pd.DataFrame,
    out_path: str | Path,
    title: str = "Latent PCA: Empirical Position vs Synthetic",
) -> None:
    synth = synth_embeddings_df.copy()
    empirical = add_empirical_group_column(empirical_embeddings_df, path_col="artifact_path")

    z_cols = [c for c in synth.columns if c.startswith("z")]
    z_s = synth[z_cols].to_numpy(dtype=float)
    z_e = empirical[z_cols].to_numpy(dtype=float)

    pca = PCA(n_components=2)
    z_join = np.concatenate([z_s, z_e], axis=0)
    z2 = pca.fit_transform(z_join)

    n_s = z_s.shape[0]
    z2_s = z2[:n_s]
    z2_e = z2[n_s:]

    empirical = empirical.reset_index(drop=True)
    empirical["pc1"] = z2_e[:, 0]
    empirical["pc2"] = z2_e[:, 1]

    out_file = Path(out_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.scatter(z2_s[:, 0], z2_s[:, 1], s=8, alpha=0.15, color="gray", label="Synthetic val")

    groups = sorted(empirical["empirical_group"].unique().tolist())
    cmap = plt.cm.get_cmap("tab10", max(1, len(groups)))
    for i, group in enumerate(groups):
        g = empirical[empirical["empirical_group"] == group]
        ax.scatter(g["pc1"], g["pc2"], s=18, alpha=0.85, color=cmap(i), label=group)

    ax.set_title(title)
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.grid(alpha=0.2)
    ax.legend(markerscale=1.2, fontsize=8)
    fig.tight_layout()
    fig.savefig(out_file, dpi=180)
    plt.close(fig)


def _sample_subset(df: pd.DataFrame, max_points: int | None, seed: int) -> pd.DataFrame:
    if max_points is None or max_points <= 0 or len(df) <= max_points:
        return df.copy()
    return df.sample(n=max_points, random_state=seed).reset_index(drop=True)


def build_umap_preview_dataframe(
    synth_embeddings_df: pd.DataFrame,
    empirical_embeddings_df: pd.DataFrame,
    max_synth: int,
    max_empirical: int,
    seed: int,
) -> pd.DataFrame:
    z_cols = [c for c in synth_embeddings_df.columns if c.startswith("z")]
    synth = synth_embeddings_df[["artifact_path"] + z_cols].copy()
    synth["source"] = "synthetic_val"
    synth["empirical_group"] = "synthetic"
    synth = _sample_subset(synth, max_points=max_synth, seed=seed)

    empirical = add_empirical_group_column(empirical_embeddings_df, path_col="artifact_path")
    empirical = empirical[["artifact_path", "empirical_group"] + z_cols].copy()
    empirical["source"] = "empirical"
    empirical = _sample_subset(empirical, max_points=max_empirical, seed=seed + 1)

    cols = ["artifact_path", "source", "empirical_group"] + z_cols
    return pd.concat([synth[cols], empirical[cols]], axis=0, ignore_index=True)


def compute_umap_3d_embeddings(
    embeddings_df: pd.DataFrame,
    random_state: int,
    n_neighbors: int,
    min_dist: float,
    metric: str,
) -> tuple[pd.DataFrame, dict]:
    try:
        import umap
    except ImportError as exc:
        raise ImportError(
            "UMAP is not installed. Install dependency `umap-learn` to enable 3D UMAP previews."
        ) from exc

    z_cols = [c for c in embeddings_df.columns if c.startswith("z")]
    z = embeddings_df[z_cols].to_numpy(dtype=float)
    n = z.shape[0]
    if n < 3:
        raise ValueError("Need at least 3 points to compute 3D UMAP.")

    nn = int(min(max(2, n_neighbors), max(2, n - 1)))
    reducer = umap.UMAP(
        n_components=3,
        n_neighbors=nn,
        min_dist=float(min_dist),
        metric=metric,
        random_state=int(random_state),
    )
    coords = reducer.fit_transform(z)

    out = embeddings_df.copy()
    out["umap1"] = coords[:, 0]
    out["umap2"] = coords[:, 1]
    out["umap3"] = coords[:, 2]

    meta = {
        "n_neighbors_used": nn,
        "min_dist": float(min_dist),
        "metric": metric,
        "random_state": int(random_state),
    }
    return out, meta


def plot_umap_3d_preview(
    umap_df: pd.DataFrame,
    out_path: str | Path,
    title: str = "3D UMAP: Synthetic vs Empirical",
) -> None:
    out_file = Path(out_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111, projection="3d")

    synth = umap_df[umap_df["source"] == "synthetic_val"]
    empirical = umap_df[umap_df["source"] == "empirical"]
    if len(synth) > 0:
        ax.scatter(
            synth["umap1"],
            synth["umap2"],
            synth["umap3"],
            s=6,
            alpha=0.12,
            color="gray",
            label="Synthetic val",
        )

    groups = sorted(empirical["empirical_group"].unique().tolist())
    cmap = plt.cm.get_cmap("tab10", max(1, len(groups)))
    for i, group in enumerate(groups):
        g = empirical[empirical["empirical_group"] == group]
        ax.scatter(
            g["umap1"],
            g["umap2"],
            g["umap3"],
            s=18,
            alpha=0.9,
            color=cmap(i),
            label=group,
        )

    ax.set_title(title)
    ax.set_xlabel("UMAP-1")
    ax.set_ylabel("UMAP-2")
    ax.set_zlabel("UMAP-3")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_file, dpi=180)
    plt.close(fig)


def plot_umap_3d_empirical_only(
    umap_df: pd.DataFrame,
    out_path: str | Path,
    title: str = "3D UMAP: Empirical by Group",
) -> None:
    out_file = Path(out_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    empirical = umap_df[umap_df["source"] == "empirical"].copy()
    if empirical.empty:
        return

    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111, projection="3d")

    groups = sorted(empirical["empirical_group"].unique().tolist())
    cmap = plt.cm.get_cmap("tab10", max(1, len(groups)))
    for i, group in enumerate(groups):
        g = empirical[empirical["empirical_group"] == group]
        ax.scatter(
            g["umap1"],
            g["umap2"],
            g["umap3"],
            s=20,
            alpha=0.9,
            color=cmap(i),
            label=group,
        )

    ax.set_title(title)
    ax.set_xlabel("UMAP-1")
    ax.set_ylabel("UMAP-2")
    ax.set_zlabel("UMAP-3")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_file, dpi=180)
    plt.close(fig)


def save_pointcloud_thumbnail(
    points: np.ndarray,
    out_path: str | Path,
    max_points: int = 2048,
    image_size_px: int = 320,
    seed: int = 42,
    elev: float = 22.0,
    azim: float = 35.0,
) -> None:
    out_file = Path(out_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)
    pts = _downsample_points(np.asarray(points, dtype=np.float32), max_points=max_points, rng=rng)

    dpi = 120
    fig_size = float(max(64, image_size_px)) / float(dpi)
    fig = plt.figure(figsize=(fig_size, fig_size), dpi=dpi)
    ax = fig.add_subplot(111, projection="3d")
    ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2], s=1.0, alpha=0.92, color="#1f77b4", linewidths=0)
    _set_equal_3d_axes(ax, pts)
    ax.view_init(elev=elev, azim=azim)
    ax.set_axis_off()
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
    fig.savefig(out_file, dpi=dpi)
    plt.close(fig)


def attach_umap_pointcloud_previews(
    umap_df: pd.DataFrame,
    cloud_pairs_by_source: Dict[str, Dict[str, tuple[np.ndarray, np.ndarray]]],
    previews_dir: str | Path,
    max_points: int = 2048,
    image_size_px: int = 320,
    seed: int = 42,
) -> tuple[pd.DataFrame, dict]:
    required = {"artifact_path", "source"}
    missing = required - set(umap_df.columns)
    if missing:
        raise ValueError(f"UMAP dataframe missing required columns for preview generation: {sorted(missing)}")

    out_dir = Path(previews_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    out = umap_df.copy()
    preview_map: Dict[tuple[str, str], str] = {}
    generated = 0
    missing_clouds = 0

    for row in out.itertuples(index=False):
        source = str(getattr(row, "source"))
        artifact = str(getattr(row, "artifact_path"))
        key = (source, artifact)

        if key in preview_map:
            continue

        source_clouds = cloud_pairs_by_source.get(source, {})
        pair = source_clouds.get(artifact)
        if pair is None:
            preview_map[key] = ""
            missing_clouds += 1
            continue

        point_cloud = pair[0]
        stem = sha1(f"{source}|{artifact}".encode("utf-8")).hexdigest()[:16]
        filename = f"{source}_{stem}.png"
        out_file = out_dir / filename
        save_pointcloud_thumbnail(
            points=point_cloud,
            out_path=out_file,
            max_points=max_points,
            image_size_px=image_size_px,
            seed=seed,
        )
        preview_map[key] = filename
        generated += 1

    out["preview_image"] = [
        preview_map.get((str(src), str(path)), "")
        for src, path in zip(out["source"], out["artifact_path"])
    ]

    stats = {
        "num_preview_points": int(out.shape[0]),
        "num_previews_generated": int(generated),
        "num_previews_missing_clouds": int(missing_clouds),
        "preview_dir": str(out_dir.resolve()),
    }
    return out, stats


def _preview_path_for_html(preview_value: object, html_dir: Path, preview_subdir: str) -> str:
    if pd.isna(preview_value):
        return ""
    s = str(preview_value).strip()
    if not s:
        return ""
    if s.startswith("http://") or s.startswith("https://"):
        return s

    p = Path(s)
    if p.is_absolute():
        try:
            p = p.relative_to(html_dir)
            return p.as_posix()
        except Exception:
            return p.as_posix()

    return (Path(preview_subdir) / p).as_posix()


def _format_float_for_customdata(series: pd.Series | None) -> np.ndarray:
    if series is None:
        return np.array([""] * 0, dtype=object)
    arr = series.to_numpy()
    out: List[object] = []
    for value in arr:
        if pd.isna(value):
            out.append("")
        else:
            out.append(float(value))
    return np.asarray(out, dtype=object)


def _make_customdata(
    df: pd.DataFrame,
    html_dir: Path,
    preview_subdir: str,
    distance_col: str | None,
) -> np.ndarray:
    preview_col = df["preview_image"] if "preview_image" in df.columns else pd.Series([""] * len(df))
    preview_rel = [
        _preview_path_for_html(v, html_dir=html_dir, preview_subdir=preview_subdir)
        for v in preview_col.tolist()
    ]
    group = df["empirical_group"] if "empirical_group" in df.columns else pd.Series([""] * len(df))
    nn_dist = _format_float_for_customdata(df["nn_dist_to_synth"] if "nn_dist_to_synth" in df.columns else None)
    nn_pct = _format_float_for_customdata(
        df["nn_dist_percentile_vs_synth"] if "nn_dist_percentile_vs_synth" in df.columns else None
    )
    md2 = _format_float_for_customdata(df["mahalanobis2_vs_synth"] if "mahalanobis2_vs_synth" in df.columns else None)
    selected_dist = _format_float_for_customdata(df[distance_col] if distance_col and distance_col in df.columns else None)

    if nn_dist.shape[0] == 0:
        nn_dist = np.asarray([""] * len(df), dtype=object)
    if nn_pct.shape[0] == 0:
        nn_pct = np.asarray([""] * len(df), dtype=object)
    if md2.shape[0] == 0:
        md2 = np.asarray([""] * len(df), dtype=object)
    if selected_dist.shape[0] == 0:
        selected_dist = np.asarray([""] * len(df), dtype=object)

    return np.asarray(
        [
            [
                str(df.iloc[i]["artifact_path"]),
                str(df.iloc[i]["source"]),
                str(group.iloc[i]),
                str(preview_rel[i]),
                nn_dist[i],
                nn_pct[i],
                md2[i],
                selected_dist[i],
            ]
            for i in range(len(df))
        ],
        dtype=object,
    )


def _write_interactive_umap_html_with_click_panel(
    fig,
    out_file: Path,
    title: str,
    distance_col: str | None,
) -> None:
    plot_html = fig.to_html(
        include_plotlyjs="cdn",
        full_html=False,
        div_id="umap3d_plot",
        config={"scrollZoom": True, "displaylogo": False, "responsive": True},
    )
    distance_label = distance_col if distance_col is not None else ""
    html_doc = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>{title}</title>
  <style>
    body {{
      margin: 0;
      font-family: "IBM Plex Sans", "Segoe UI", sans-serif;
      background: #f5f7fb;
      color: #1b2430;
    }}
    .layout {{
      display: flex;
      gap: 12px;
      padding: 12px;
      min-height: 100vh;
      box-sizing: border-box;
    }}
    .plot-wrap {{
      flex: 1 1 auto;
      min-width: 0;
      background: #ffffff;
      border: 1px solid #d9e0ea;
      border-radius: 10px;
      overflow: hidden;
    }}
    .panel {{
      width: 340px;
      max-width: 42vw;
      background: #ffffff;
      border: 1px solid #d9e0ea;
      border-radius: 10px;
      padding: 12px;
      box-sizing: border-box;
    }}
    .panel h3 {{
      margin: 0 0 8px 0;
      font-size: 16px;
    }}
    .meta {{
      font-size: 12px;
      line-height: 1.45;
      display: grid;
      grid-template-columns: 1fr;
      gap: 4px;
      margin-bottom: 10px;
      word-break: break-all;
    }}
    .k {{
      color: #5f6b7a;
      font-weight: 600;
      margin-right: 4px;
    }}
    .thumb {{
      width: 100%;
      border-radius: 8px;
      border: 1px solid #d9e0ea;
      background: #fafbfd;
      display: none;
    }}
    .placeholder {{
      height: 240px;
      border-radius: 8px;
      border: 1px dashed #c8d2df;
      display: flex;
      align-items: center;
      justify-content: center;
      color: #6c7888;
      font-size: 12px;
      text-align: center;
      padding: 8px;
      box-sizing: border-box;
      background: #fafbfd;
    }}
    .hint {{
      margin-top: 8px;
      font-size: 11px;
      color: #6c7888;
    }}
    @media (max-width: 1080px) {{
      .layout {{
        flex-direction: column;
      }}
      .panel {{
        width: 100%;
        max-width: none;
      }}
    }}
  </style>
</head>
<body>
  <div class="layout">
    <div class="plot-wrap">{plot_html}</div>
    <aside class="panel">
      <h3>Selected Artifact</h3>
      <div class="meta">
        <div><span class="k">artifact:</span><span id="meta-artifact">none</span></div>
        <div><span class="k">source:</span><span id="meta-source">-</span></div>
        <div><span class="k">group:</span><span id="meta-group">-</span></div>
        <div><span class="k">nn_dist_to_synth:</span><span id="meta-nn">-</span></div>
        <div><span class="k">nn_dist_percentile:</span><span id="meta-nnpct">-</span></div>
        <div><span class="k">mahalanobis2:</span><span id="meta-md2">-</span></div>
        <div><span class="k">{distance_label if distance_label else "distance"}:</span><span id="meta-selected-distance">-</span></div>
      </div>
      <img id="thumb" class="thumb" alt="Artifact point-cloud preview" />
      <div id="placeholder" class="placeholder">Click a point in the 3D embedding to preview the artifact point cloud.</div>
      <div class="hint">Tip: rotate/zoom in 3D, then click any point to inspect it.</div>
    </aside>
  </div>

  <script>
    (function() {{
      const plot = document.getElementById("umap3d_plot");
      const elArtifact = document.getElementById("meta-artifact");
      const elSource = document.getElementById("meta-source");
      const elGroup = document.getElementById("meta-group");
      const elNn = document.getElementById("meta-nn");
      const elNnPct = document.getElementById("meta-nnpct");
      const elMd2 = document.getElementById("meta-md2");
      const elDist = document.getElementById("meta-selected-distance");
      const img = document.getElementById("thumb");
      const placeholder = document.getElementById("placeholder");

      function toNumberString(v, digits) {{
        if (v === null || v === undefined || v === "") return "-";
        const num = Number(v);
        if (Number.isNaN(num)) return "-";
        return num.toFixed(digits);
      }}

      function setText(el, value) {{
        el.textContent = (value === null || value === undefined || value === "") ? "-" : String(value);
      }}

      function showPreview(src) {{
        if (!src) {{
          img.style.display = "none";
          img.removeAttribute("src");
          placeholder.style.display = "flex";
          return;
        }}
        img.src = src;
        img.style.display = "block";
        placeholder.style.display = "none";
      }}

      if (!plot || typeof plot.on !== "function") {{
        return;
      }}

      plot.on("plotly_click", function(eventData) {{
        if (!eventData || !eventData.points || eventData.points.length === 0) return;
        const pt = eventData.points[0];
        const cd = Array.isArray(pt.customdata) ? pt.customdata : [];

        const artifact = cd[0] || pt.text || "";
        const source = cd[1] || "";
        const group = cd[2] || "";
        const preview = cd[3] || "";
        const nnDist = cd[4];
        const nnPct = cd[5];
        const md2 = cd[6];
        const selectedDist = cd[7];

        setText(elArtifact, artifact);
        setText(elSource, source);
        setText(elGroup, group);
        setText(elNn, toNumberString(nnDist, 5));
        setText(elNnPct, toNumberString(nnPct, 4));
        setText(elMd2, toNumberString(md2, 5));
        setText(elDist, toNumberString(selectedDist, 5));
        showPreview(preview);
      }});
    }})();
  </script>
</body>
</html>
"""
    out_file.write_text(html_doc, encoding="utf-8")


def save_interactive_umap_3d_html(
    umap_df: pd.DataFrame,
    out_path: str | Path,
    title: str = "Interactive 3D UMAP: Synthetic vs Empirical",
    point_size: int = 4,
    preview_subdir: str = "umap3d_previews",
) -> None:
    try:
        import plotly.graph_objects as go
    except ImportError as exc:
        raise ImportError(
            "Plotly is not installed. Install dependency `plotly` to export interactive HTML previews."
        ) from exc

    out_file = Path(out_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    required = {"artifact_path", "source", "empirical_group", "umap1", "umap2", "umap3"}
    missing = required - set(umap_df.columns)
    if missing:
        raise ValueError(f"UMAP dataframe missing required columns: {sorted(missing)}")

    fig = go.Figure()

    synth = umap_df[umap_df["source"] == "synthetic_val"]
    if len(synth) > 0:
        fig.add_trace(
            go.Scatter3d(
                x=synth["umap1"],
                y=synth["umap2"],
                z=synth["umap3"],
                mode="markers",
                name="synthetic_val",
                marker=dict(size=max(2, point_size - 1), color="rgba(120,120,120,0.35)"),
                customdata=_make_customdata(
                    synth,
                    html_dir=out_file.parent,
                    preview_subdir=preview_subdir,
                    distance_col=None,
                ),
                hovertemplate=(
                    "artifact=%{customdata[0]}<br>source=synthetic_val"
                    "<br>umap=(%{x:.3f}, %{y:.3f}, %{z:.3f})<extra></extra>"
                ),
            )
        )

    empirical = umap_df[umap_df["source"] == "empirical"]
    groups = sorted(empirical["empirical_group"].unique().tolist())
    colors = [
        "#1f77b4",
        "#ff7f0e",
        "#2ca02c",
        "#d62728",
        "#9467bd",
        "#8c564b",
        "#e377c2",
        "#7f7f7f",
        "#bcbd22",
        "#17becf",
    ]
    for i, group in enumerate(groups):
        g = empirical[empirical["empirical_group"] == group]
        fig.add_trace(
            go.Scatter3d(
                x=g["umap1"],
                y=g["umap2"],
                z=g["umap3"],
                mode="markers",
                name=group,
                marker=dict(size=point_size, color=colors[i % len(colors)], opacity=0.92),
                customdata=_make_customdata(
                    g,
                    html_dir=out_file.parent,
                    preview_subdir=preview_subdir,
                    distance_col=None,
                ),
                hovertemplate=(
                    "artifact=%{customdata[0]}<br>source=empirical"
                    f"<br>group={group}"
                    "<br>umap=(%{x:.3f}, %{y:.3f}, %{z:.3f})<extra></extra>"
                ),
            )
        )

    fig.update_layout(
        title=title,
        scene=dict(
            xaxis_title="UMAP-1",
            yaxis_title="UMAP-2",
            zaxis_title="UMAP-3",
        ),
        legend=dict(itemsizing="constant"),
        margin=dict(l=0, r=0, t=40, b=0),
    )
    _write_interactive_umap_html_with_click_panel(
        fig=fig,
        out_file=out_file,
        title=title,
        distance_col=None,
    )


def save_interactive_umap_3d_distance_html(
    umap_df: pd.DataFrame,
    out_path: str | Path,
    distance_col: str = "nn_dist_to_synth",
    title: str = "Interactive 3D UMAP: Empirical Distance to Synthetic",
    point_size: int = 4,
    preview_subdir: str = "umap3d_previews",
) -> None:
    try:
        import plotly.graph_objects as go
    except ImportError as exc:
        raise ImportError(
            "Plotly is not installed. Install dependency `plotly` to export interactive HTML previews."
        ) from exc

    out_file = Path(out_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    required = {"artifact_path", "source", "umap1", "umap2", "umap3", distance_col}
    missing = required - set(umap_df.columns)
    if missing:
        raise ValueError(f"UMAP dataframe missing required columns: {sorted(missing)}")

    fig = go.Figure()

    synth = umap_df[umap_df["source"] == "synthetic_val"]
    if len(synth) > 0:
        fig.add_trace(
            go.Scatter3d(
                x=synth["umap1"],
                y=synth["umap2"],
                z=synth["umap3"],
                mode="markers",
                name="synthetic_val",
                marker=dict(size=max(2, point_size - 1), color="rgba(120,120,120,0.3)"),
                customdata=_make_customdata(
                    synth,
                    html_dir=out_file.parent,
                    preview_subdir=preview_subdir,
                    distance_col=distance_col,
                ),
                hovertemplate=(
                    "artifact=%{customdata[0]}<br>source=synthetic_val"
                    "<br>umap=(%{x:.3f}, %{y:.3f}, %{z:.3f})<extra></extra>"
                ),
            )
        )

    empirical = umap_df[umap_df["source"] == "empirical"].copy()
    fig.add_trace(
        go.Scatter3d(
            x=empirical["umap1"],
            y=empirical["umap2"],
            z=empirical["umap3"],
            mode="markers",
            name="empirical",
            marker=dict(
                size=point_size,
                color=empirical[distance_col],
                colorscale="Viridis",
                opacity=0.94,
                colorbar=dict(title=distance_col),
            ),
            customdata=_make_customdata(
                empirical,
                html_dir=out_file.parent,
                preview_subdir=preview_subdir,
                distance_col=distance_col,
            ),
            hovertemplate=(
                "artifact=%{customdata[0]}<br>source=empirical"
                f"<br>{distance_col}=%{{marker.color:.4f}}"
                "<br>umap=(%{x:.3f}, %{y:.3f}, %{z:.3f})<extra></extra>"
            ),
        )
    )

    fig.update_layout(
        title=title,
        scene=dict(
            xaxis_title="UMAP-1",
            yaxis_title="UMAP-2",
            zaxis_title="UMAP-3",
        ),
        margin=dict(l=0, r=0, t=40, b=0),
    )
    _write_interactive_umap_html_with_click_panel(
        fig=fig,
        out_file=out_file,
        title=title,
        distance_col=distance_col,
    )


def compute_empirical_synthetic_proximity(
    synth_embeddings_df: pd.DataFrame,
    empirical_embeddings_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, dict, np.ndarray]:
    z_cols = [c for c in synth_embeddings_df.columns if c.startswith("z")]
    z_s = synth_embeddings_df[z_cols].to_numpy(dtype=float)
    z_e = empirical_embeddings_df[z_cols].to_numpy(dtype=float)
    synth_paths = synth_embeddings_df["artifact_path"].tolist()

    if z_s.shape[0] < 3:
        raise ValueError("Need at least 3 synthetic embeddings for proximity diagnostics.")
    if z_e.shape[0] < 1:
        raise ValueError("Need at least 1 empirical embedding for proximity diagnostics.")

    nn_emp = NearestNeighbors(n_neighbors=1, metric="euclidean")
    nn_emp.fit(z_s)
    emp_dist, emp_idx = nn_emp.kneighbors(z_e, n_neighbors=1)
    emp_dist = emp_dist[:, 0]
    emp_idx = emp_idx[:, 0]

    nn_synth = NearestNeighbors(n_neighbors=2, metric="euclidean")
    nn_synth.fit(z_s)
    synth_dist, _ = nn_synth.kneighbors(z_s, n_neighbors=2)
    synth_nn = synth_dist[:, 1]

    sorted_synth_nn = np.sort(synth_nn)
    nn_percentile = np.searchsorted(sorted_synth_nn, emp_dist, side="right") / float(len(sorted_synth_nn))

    mu = np.mean(z_s, axis=0)
    cov = np.cov(z_s, rowvar=False)
    eps = max(1e-8, 1e-6 * float(np.trace(cov)) / max(1, cov.shape[0]))
    cov_reg = cov + eps * np.eye(cov.shape[0], dtype=float)
    cov_inv = np.linalg.pinv(cov_reg)

    d_s = z_s - mu[None, :]
    md2_s = np.einsum("bi,ij,bj->b", d_s, cov_inv, d_s)
    d_e = z_e - mu[None, :]
    md2_e = np.einsum("bi,ij,bj->b", d_e, cov_inv, d_e)

    sorted_md2_s = np.sort(md2_s)
    md2_percentile = np.searchsorted(sorted_md2_s, md2_e, side="right") / float(len(sorted_md2_s))

    empirical = add_empirical_group_column(empirical_embeddings_df, path_col="artifact_path")
    per_empirical = pd.DataFrame(
        {
            "artifact_path": empirical["artifact_path"].tolist(),
            "empirical_group": empirical["empirical_group"].tolist(),
            "nearest_synth_artifact": [synth_paths[i] for i in emp_idx.tolist()],
            "nn_dist_to_synth": emp_dist.astype(float),
            "nn_dist_percentile_vs_synth": nn_percentile.astype(float),
            "mahalanobis2_vs_synth": md2_e.astype(float),
            "mahalanobis2_percentile_vs_synth": md2_percentile.astype(float),
        }
    )

    group_summary = (
        per_empirical.groupby("empirical_group")
        .agg(
            count=("artifact_path", "size"),
            nn_dist_mean=("nn_dist_to_synth", "mean"),
            nn_dist_median=("nn_dist_to_synth", "median"),
            nn_dist_q90=("nn_dist_to_synth", lambda x: float(np.quantile(np.asarray(x, dtype=float), 0.90))),
            md2_mean=("mahalanobis2_vs_synth", "mean"),
            md2_median=("mahalanobis2_vs_synth", "median"),
        )
        .reset_index()
    )

    q95_nn = float(np.quantile(synth_nn, 0.95))
    q99_nn = float(np.quantile(synth_nn, 0.99))
    q95_md2 = float(np.quantile(md2_s, 0.95))
    q99_md2 = float(np.quantile(md2_s, 0.99))

    stats = {
        "synthetic_nn_mean": float(np.mean(synth_nn)),
        "synthetic_nn_median": float(np.median(synth_nn)),
        "empirical_nn_mean": float(np.mean(emp_dist)),
        "empirical_nn_median": float(np.median(emp_dist)),
        "nn_q95_threshold": q95_nn,
        "nn_q99_threshold": q99_nn,
        "empirical_frac_above_nn_q95": float(np.mean(emp_dist > q95_nn)),
        "empirical_frac_above_nn_q99": float(np.mean(emp_dist > q99_nn)),
        "mahalanobis_q95_threshold": q95_md2,
        "mahalanobis_q99_threshold": q99_md2,
        "empirical_frac_above_mahalanobis_q95": float(np.mean(md2_e > q95_md2)),
        "empirical_frac_above_mahalanobis_q99": float(np.mean(md2_e > q99_md2)),
    }

    return per_empirical, group_summary, stats, synth_nn


def plot_nn_distance_comparison(
    synth_nn_dist: np.ndarray,
    empirical_nn_dist: np.ndarray,
    out_path: str | Path,
) -> None:
    out_file = Path(out_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(synth_nn_dist, bins=40, alpha=0.65, label="Synthetic->nearest synthetic")
    ax.hist(empirical_nn_dist, bins=40, alpha=0.65, label="Empirical->nearest synthetic")
    ax.set_title("Nearest-Neighbor Distance to Synthetic Latent Space")
    ax.set_xlabel("Euclidean distance")
    ax.set_ylabel("Count")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_file, dpi=180)
    plt.close(fig)


def plot_empirical_group_proximity_boxplot(
    per_empirical_df: pd.DataFrame,
    out_path: str | Path,
) -> None:
    out_file = Path(out_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    groups = sorted(per_empirical_df["empirical_group"].unique().tolist())
    data = [
        per_empirical_df.loc[per_empirical_df["empirical_group"] == g, "nn_dist_to_synth"].to_numpy(dtype=float)
        for g in groups
    ]

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.boxplot(data, labels=groups, showfliers=True)
    ax.set_title("Empirical Groups: Distance to Synthetic Latent Space")
    ax.set_ylabel("NN distance to synthetic")
    ax.grid(alpha=0.2, axis="y")
    fig.tight_layout()
    fig.savefig(out_file, dpi=180)
    plt.close(fig)


def merge_embeddings_with_params(
    embeddings_df: pd.DataFrame,
    params_df: pd.DataFrame,
    embedding_key_col: str,
    params_key_col: str,
) -> pd.DataFrame:
    emb = embeddings_df.copy()
    prm = params_df.copy()

    emb["_key_norm"] = emb[embedding_key_col].map(normalize_key)
    prm["_key_norm"] = prm[params_key_col].map(normalize_key)

    merged = emb.merge(prm, how="inner", on="_key_norm", suffixes=("", "_param"))
    return merged.drop(columns=["_key_norm"])


def run_factor_recovery(
    train_embeddings_df: pd.DataFrame,
    val_embeddings_df: pd.DataFrame,
    params_csv: str | Path,
    params_key_col: str,
    param_columns: Sequence[str] | None,
    alpha: float,
    out_dir: str | Path,
) -> dict:
    params_df = pd.read_csv(params_csv)
    if params_key_col not in params_df.columns:
        raise ValueError(f"params_key_col {params_key_col} not found in params CSV")

    train_merged = merge_embeddings_with_params(
        embeddings_df=train_embeddings_df,
        params_df=params_df,
        embedding_key_col="artifact_path",
        params_key_col=params_key_col,
    )
    val_merged = merge_embeddings_with_params(
        embeddings_df=val_embeddings_df,
        params_df=params_df,
        embedding_key_col="artifact_path",
        params_key_col=params_key_col,
    )

    z_cols = [c for c in train_embeddings_df.columns if c.startswith("z")]

    if param_columns is None or len(param_columns) == 0:
        ignore = {params_key_col}
        param_columns = [
            c
            for c in params_df.columns
            if c not in ignore and pd.api.types.is_numeric_dtype(params_df[c])
        ]
    else:
        missing = [c for c in param_columns if c not in params_df.columns]
        if missing:
            raise ValueError(f"Missing param columns in params CSV: {missing}")

    if not param_columns:
        raise ValueError("No parameter columns available for factor recovery.")

    x_train = train_merged[z_cols].to_numpy(dtype=float)
    y_train = train_merged[list(param_columns)].to_numpy(dtype=float)
    x_val = val_merged[z_cols].to_numpy(dtype=float)
    y_val = val_merged[list(param_columns)].to_numpy(dtype=float)

    if x_train.shape[0] < 5 or x_val.shape[0] < 5:
        raise ValueError("Insufficient matched samples for factor recovery.")

    model = MultiOutputRegressor(Ridge(alpha=alpha))
    model.fit(x_train, y_train)
    y_pred = model.predict(x_val)

    per_param_r2 = r2_score(y_val, y_pred, multioutput="raw_values")
    mean_r2 = float(np.mean(per_param_r2))

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    pred_df = val_merged[["artifact_path"]].copy()
    for i, col in enumerate(param_columns):
        pred_df[f"true_{col}"] = y_val[:, i]
        pred_df[f"pred_{col}"] = y_pred[:, i]
    pred_df.to_csv(out_path / "factor_recovery_predictions.csv", index=False)

    n_cols = min(3, len(param_columns))
    n_rows = int(np.ceil(len(param_columns) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 4 * n_rows))
    if not isinstance(axes, np.ndarray):
        axes = np.array([[axes]])
    axes_flat = axes.ravel()

    for i, col in enumerate(param_columns):
        ax = axes_flat[i]
        ax.scatter(y_val[:, i], y_pred[:, i], s=12, alpha=0.8)
        lo = float(min(y_val[:, i].min(), y_pred[:, i].min()))
        hi = float(max(y_val[:, i].max(), y_pred[:, i].max()))
        ax.plot([lo, hi], [lo, hi], linestyle="--", color="tab:red", linewidth=1)
        ax.set_title(f"{col} (R2={per_param_r2[i]:.3f})")
        ax.set_xlabel("True")
        ax.set_ylabel("Pred")
        ax.grid(alpha=0.2)

    for j in range(len(param_columns), len(axes_flat)):
        axes_flat[j].axis("off")

    fig.tight_layout()
    fig.savefig(out_path / "factor_recovery_scatter.png", dpi=180)
    plt.close(fig)

    return {
        "train_matched": int(x_train.shape[0]),
        "val_matched": int(x_val.shape[0]),
        "param_columns": list(param_columns),
        "per_param_r2": {col: float(r2) for col, r2 in zip(param_columns, per_param_r2.tolist())},
        "mean_r2": mean_r2,
    }


def choose_farthest_pair(embeddings_df: pd.DataFrame, seed: int, max_candidates: int = 120) -> tuple[int, int]:
    z_cols = [c for c in embeddings_df.columns if c.startswith("z")]
    z = embeddings_df[z_cols].to_numpy(dtype=float)
    n = z.shape[0]
    if n < 2:
        raise ValueError("Need at least 2 embeddings to choose interpolation pair.")

    if n > max_candidates:
        rng = np.random.default_rng(seed)
        idx_subset = rng.choice(n, size=max_candidates, replace=False)
        z_sub = z[idx_subset]
    else:
        idx_subset = np.arange(n)
        z_sub = z

    # Pairwise squared Euclidean distances.
    diffs = z_sub[:, None, :] - z_sub[None, :, :]
    d2 = np.sum(diffs * diffs, axis=-1)
    i_sub, j_sub = np.unravel_index(np.argmax(d2), d2.shape)

    i = int(idx_subset[i_sub])
    j = int(idx_subset[j_sub])
    if i == j:
        j = int((i + 1) % n)
    return i, j


def save_interpolation_strip_plot(
    model: PointNetFoldingVAE,
    z_start: np.ndarray,
    z_end: np.ndarray,
    out_path: str | Path,
    device: torch.device,
    num_frames_to_show: int,
    max_points: int,
    seed: int,
) -> None:
    out_file = Path(out_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    model.eval()
    z0 = torch.as_tensor(z_start, dtype=torch.float32, device=device)
    z1 = torch.as_tensor(z_end, dtype=torch.float32, device=device)

    n = max(2, num_frames_to_show)
    alphas = torch.linspace(0.0, 1.0, steps=n, device=device)
    z_batch = torch.stack([(1.0 - a) * z0 + a * z1 for a in alphas], dim=0)

    with torch.no_grad():
        frames = model.decode(z_batch).detach().cpu().numpy()

    fig = plt.figure(figsize=(3.2 * n, 3.2))
    rng = np.random.default_rng(seed)

    for i in range(n):
        ax = fig.add_subplot(1, n, i + 1, projection="3d")
        pts = _downsample_points(frames[i], max_points=max_points, rng=rng)
        ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2], s=1)
        _set_equal_3d_axes(ax, pts)
        ax.set_axis_off()
        ax.set_title(f"a={float(alphas[i]):.2f}")

    fig.tight_layout()
    fig.savefig(out_file, dpi=180)
    plt.close(fig)


def infer_default_metrics_csv(checkpoint_path: str | Path) -> Path:
    ckpt_path = Path(checkpoint_path)
    # expected: runs/<name>/checkpoints/best.pt
    parent = ckpt_path.parent
    if parent.name == "checkpoints":
        return parent.parent / "metrics.csv"
    return ckpt_path.parent / "metrics.csv"


def make_cache_dir(enabled: bool, data_dir: str | Path, cache_root: str | Path | None) -> Path | None:
    if not enabled:
        return None
    data_root = Path(data_dir)
    if cache_root is None:
        return data_root / ".point_cache"
    return Path(cache_root)


def save_embeddings_and_errors(
    result: DatasetEvalResult,
    output_dir: str | Path,
) -> None:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    result.errors_df.to_csv(out / "reconstruction_errors.csv", index=False)
    result.embeddings_df.to_csv(out / "embeddings.csv", index=False)


def save_reconstruction_gallery(
    result: DatasetEvalResult,
    output_dir: str | Path,
    num_best: int,
    num_worst: int,
    num_random: int,
    max_points: int,
    seed: int,
) -> List[str]:
    chosen = select_reconstruction_examples(
        errors_df=result.errors_df,
        num_best=num_best,
        num_worst=num_worst,
        num_random=num_random,
        seed=seed,
    )

    score_lookup = {r["artifact_path"]: r["chamfer"] for r in result.errors_df.to_dict(orient="records")}

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    for existing in out.glob("*.png"):
        existing.unlink()

    for i, artifact in enumerate(chosen):
        if artifact not in result.cloud_pairs:
            continue
        points, recon = result.cloud_pairs[artifact]
        score = score_lookup.get(artifact, float("nan"))
        save_reconstruction_plot(
            input_points=points,
            recon_points=recon,
            out_path=out / f"{i:03d}_{Path(artifact).stem}.png",
            title=f"{artifact} | chamfer={score:.6f}",
            max_points=max_points,
            seed=seed + i,
        )
    return chosen


def save_interpolation_artifacts(
    model: PointNetFoldingVAE,
    embeddings_df: pd.DataFrame,
    output_dir: str | Path,
    device: torch.device,
    steps: int,
    seed: int,
    file_a: str | None,
    file_b: str | None,
    max_points_in_strip: int,
) -> dict:
    z_cols = [c for c in embeddings_df.columns if c.startswith("z")]
    if file_a is not None and file_b is not None:
        idx_a = int(embeddings_df.index[embeddings_df["artifact_path"] == file_a][0])
        idx_b = int(embeddings_df.index[embeddings_df["artifact_path"] == file_b][0])
    else:
        idx_a, idx_b = choose_farthest_pair(embeddings_df, seed=seed)

    a_name = str(embeddings_df.iloc[idx_a]["artifact_path"])
    b_name = str(embeddings_df.iloc[idx_b]["artifact_path"])

    z_a = embeddings_df.iloc[idx_a][z_cols].to_numpy(dtype=float)
    z_b = embeddings_df.iloc[idx_b][z_cols].to_numpy(dtype=float)

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    frame_paths = linear_interpolate_embeddings(
        model=model,
        z_start=z_a,
        z_end=z_b,
        steps=steps,
        out_dir=out / "frames_obj",
        file_prefix="interp",
        device=device,
    )

    save_interpolation_strip_plot(
        model=model,
        z_start=z_a,
        z_end=z_b,
        out_path=out / "interpolation_strip.png",
        device=device,
        num_frames_to_show=min(8, max(2, steps)),
        max_points=max_points_in_strip,
        seed=seed,
    )

    return {
        "file_a": a_name,
        "file_b": b_name,
        "num_frames": len(frame_paths),
        "frames_dir": str((out / "frames_obj").resolve()),
        "strip_plot": str((out / "interpolation_strip.png").resolve()),
    }


def write_markdown_summary(
    out_path: str | Path,
    summary: dict,
) -> None:
    out_file = Path(out_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    lines: List[str] = []
    lines.append("# Evaluation Summary")
    lines.append("")

    if "training" in summary:
        tr = summary["training"]
        lines.append("## 1) Training Dynamics")
        lines.append(
            f"- Best validation total loss at epoch **{tr['best_epoch']}** (val_total={tr['best_val_total']:.6f})."
        )
        lines.append("- Check `plots/training_curves.png` for total/reconstruction/KL/beta trends.")
        lines.append("")

    if "synthetic_val" in summary:
        sv = summary["synthetic_val"]
        lines.append("## 2) Held-out Synthetic Reconstruction")
        lines.append(f"- Samples: **{sv['count']}**")
        lines.append(f"- Chamfer mean/median: **{sv['chamfer_mean']:.6f} / {sv['chamfer_median']:.6f}**")
        lines.append(f"- Chamfer range: **[{sv['chamfer_min']:.6f}, {sv['chamfer_max']:.6f}]**")
        lines.append("- Use `plots/synthetic_val_recon_hist.png` and `visual/recon_synthetic_val/` for visual QA.")
        lines.append("")

    if "factor_recovery" in summary:
        fr = summary["factor_recovery"]
        lines.append("## 3) Factor Recovery (Latent -> Generator Parameters)")
        lines.append(f"- Matched train/val rows: **{fr['train_matched']} / {fr['val_matched']}**")
        lines.append(f"- Mean R2: **{fr['mean_r2']:.4f}**")
        lines.append("- Per-parameter R2:")
        for k, v in fr["per_param_r2"].items():
            lines.append(f"  - {k}: {v:.4f}")
        lines.append("- See `factor_recovery/factor_recovery_scatter.png`.")
        lines.append("")

    if "empirical" in summary:
        em = summary["empirical"]
        lines.append("## 4) Empirical Transfer")
        lines.append(f"- Empirical samples: **{em['count']}**")
        lines.append(f"- Chamfer mean/median: **{em['chamfer_mean']:.6f} / {em['chamfer_median']:.6f}**")
        lines.append("- Compare with synthetic val via `plots/recon_error_compare_synth_empirical.png`.")
        lines.append("- Inspect latent overlap via `plots/latent_pca_synth_vs_empirical.png` and `plots/latent_pca_synth_vs_empirical_by_group.png`.")
        lines.append("")

    if "empirical_embedding_position" in summary:
        ep = summary["empirical_embedding_position"]
        lines.append("## 5) Empirical Position in Synthetic Morphospace")
        lines.append(
            f"- Fraction empirical above synthetic NN q95/q99: **{ep['empirical_frac_above_nn_q95']:.3f} / {ep['empirical_frac_above_nn_q99']:.3f}**"
        )
        lines.append(
            f"- Fraction empirical above synthetic Mahalanobis q95/q99: **{ep['empirical_frac_above_mahalanobis_q95']:.3f} / {ep['empirical_frac_above_mahalanobis_q99']:.3f}**"
        )
        lines.append("- Use `empirical/proximity_to_synthetic.csv` for per-artifact nearest-synthetic diagnostics.")
        lines.append("- Use `plots/nn_distance_synth_vs_empirical.png` and `plots/empirical_group_nn_boxplot.png` for first-pass OOD checks.")
        lines.append("")

    if "empirical_umap3d" in summary:
        um = summary["empirical_umap3d"]
        lines.append("## 6) 3D UMAP Preview")
        lines.append(
            f"- Points used (synthetic/empirical): **{um['num_synth_used']} / {um['num_empirical_used']}**"
        )
        lines.append(
            f"- UMAP params: n_neighbors={um['n_neighbors_used']}, min_dist={um['min_dist']}, metric={um['metric']}"
        )
        lines.append("- Inspect `plots/umap3d_synth_vs_empirical.png` and `plots/umap3d_empirical_by_group.png`.")
        if "interactive_group_html" in um and "interactive_distance_html" in um:
            lines.append("- Interactive HTML: `plots/umap3d_interactive_by_group.html` and `plots/umap3d_interactive_nn_distance.html`.")
        if um.get("click_preview_enabled", False):
            stats = um.get("click_preview_stats", {})
            generated = int(stats.get("num_previews_generated", 0))
            missing = int(stats.get("num_previews_missing_clouds", 0))
            lines.append(
                f"- Click previews: **enabled** (`plots/umap3d_previews/`, generated={generated}, missing={missing})"
            )
        else:
            lines.append("- Click previews: disabled.")
        lines.append("- Raw 3D coordinates are in `empirical/umap3d_points.csv`.")
        lines.append("")

    if "interpolation" in summary:
        itp = summary["interpolation"]
        lines.append("## 7) Latent Interpolation")
        lines.append(f"- Pair: `{itp['file_a']}` -> `{itp['file_b']}`")
        lines.append(f"- Frames: **{itp['num_frames']}** OBJ files")
        lines.append("- Inspect `interpolation/interpolation_strip.png` and `interpolation/frames_obj/`.")
        lines.append("")

    lines.append("## How to interpret")
    lines.append("- Lower reconstruction Chamfer is better geometry fidelity.")
    lines.append("- Near-zero KL for long periods may indicate posterior collapse.")
    lines.append("- Smooth interpolation frames indicate a useful continuous morphospace.")
    lines.append("- Strong factor-recovery R2 means latent coordinates preserve generator semantics.")

    out_file.write_text("\n".join(lines), encoding="utf-8")


def save_json(path: str | Path, payload: dict) -> None:
    import json

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


__all__ = [
    "add_empirical_group_column",
    "attach_umap_pointcloud_previews",
    "build_umap_preview_dataframe",
    "DatasetEvalResult",
    "build_dataset_loader",
    "choose_farthest_pair",
    "compute_umap_3d_embeddings",
    "compute_empirical_synthetic_proximity",
    "evaluate_dataset",
    "infer_empirical_group",
    "infer_default_metrics_csv",
    "load_model_from_checkpoint",
    "make_cache_dir",
    "merge_embeddings_with_params",
    "normalize_key",
    "plot_empirical_group_proximity_boxplot",
    "plot_error_distribution_comparison",
    "plot_error_histogram",
    "plot_latent_pca",
    "plot_latent_pca_comparison",
    "plot_latent_pca_comparison_by_group",
    "plot_nn_distance_comparison",
    "plot_umap_3d_empirical_only",
    "plot_umap_3d_preview",
    "save_interactive_umap_3d_distance_html",
    "save_interactive_umap_3d_html",
    "plot_training_curves",
    "run_factor_recovery",
    "save_embeddings_and_errors",
    "save_interpolation_artifacts",
    "save_json",
    "save_reconstruction_gallery",
    "select_reconstruction_examples",
    "summarize_errors",
    "write_markdown_summary",
]
