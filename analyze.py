from __future__ import annotations

import argparse
from pathlib import Path
from typing import List

import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from morphospace_vae.data import STLPointCloudDataset
from morphospace_vae.models import PointNetFoldingVAE
from morphospace_vae.utils import linear_interpolate_embeddings, resolve_device, seed_worker


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Embed empirical STL artifacts with a trained PointNet+FoldingNet VAE.")
    parser.add_argument("--data-dir", type=str, required=True, help="Directory with empirical STL files.")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to a trained checkpoint (*.pt).")
    parser.add_argument("--output-csv", type=str, required=True, help="Output CSV path for embeddings.")

    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--embedding-mode", choices=["mu", "sample"], default="mu")
    parser.add_argument("--num-points", type=int, default=None, help="Override checkpoint num_points if needed.")
    parser.add_argument("--center", action="store_true", help="Center point clouds before encoding.")
    parser.add_argument("--unit-sphere-norm", action="store_true", help="Unit-sphere normalize clouds before encoding.")
    parser.add_argument(
        "--cache-pointclouds",
        action="store_true",
        help="Cache sampled point clouds to disk and reuse them.",
    )
    parser.add_argument(
        "--cache-dir",
        type=str,
        default=None,
        help="Optional cache root directory. Defaults to <data_dir>/.point_cache.",
    )

    parser.add_argument("--interp-file-a", type=str, default=None, help="Optional file key from dataset for interpolation start.")
    parser.add_argument("--interp-file-b", type=str, default=None, help="Optional file key from dataset for interpolation end.")
    parser.add_argument("--interp-steps", type=int, default=12)
    parser.add_argument("--interp-outdir", type=str, default=None)
    parser.add_argument("--interp-prefix", type=str, default="interp")
    return parser.parse_args()


def _load_model_from_checkpoint(checkpoint_path: Path, device: torch.device, num_points_override: int | None) -> PointNetFoldingVAE:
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


def _relative_or_name(path: str, root: Path) -> str:
    p = Path(path)
    try:
        return str(p.resolve().relative_to(root.resolve()))
    except Exception:
        return p.name


def _resolve_embedding_index(request: str, all_paths: List[str], data_root: Path) -> int:
    candidates = []
    request_path = Path(request)

    for i, p in enumerate(all_paths):
        full = Path(p)
        rel = _relative_or_name(p, data_root)
        if request == p or request == rel or request == full.name:
            candidates.append(i)
            continue
        if request_path.is_absolute() and full == request_path:
            candidates.append(i)

    if not candidates:
        raise ValueError(f"Interpolation key {request} not found in embedded artifacts.")
    if len(candidates) > 1:
        raise ValueError(
            f"Interpolation key {request} matched multiple artifacts. Use a more specific relative or full path."
        )
    return candidates[0]


def main() -> None:
    args = parse_args()
    data_root = Path(args.data_dir)
    checkpoint_path = Path(args.checkpoint)
    output_csv = Path(args.output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)

    device = resolve_device(args.device)
    model = _load_model_from_checkpoint(checkpoint_path, device=device, num_points_override=args.num_points)

    cache_dir = None
    if args.cache_pointclouds:
        cache_dir = Path(args.cache_dir) if args.cache_dir else data_root / ".point_cache"

    dataset = STLPointCloudDataset(
        root_dir=data_root,
        num_points=model.num_points,
        train=False,
        jitter_std=0.0,
        center=args.center,
        unit_sphere_norm=args.unit_sphere_norm,
        cache_dir=cache_dir,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        worker_init_fn=seed_worker,
        persistent_workers=args.num_workers > 0,
    )

    all_paths: List[str] = []
    all_embeddings: List[torch.Tensor] = []

    with torch.no_grad():
        for batch in tqdm(loader, desc="embed"):
            points = batch["points"].to(device, non_blocking=True)
            mu, logvar = model.encode(points)
            if args.embedding_mode == "mu":
                z = mu
            else:
                z = model.reparameterize(mu, logvar)

            all_embeddings.append(z.cpu())
            all_paths.extend(batch["path"])

    if not all_embeddings:
        raise RuntimeError("No embeddings produced. Check dataset path and file contents.")

    emb = torch.cat(all_embeddings, dim=0).numpy()
    columns = [f"z{i}" for i in range(emb.shape[1])]
    df = pd.DataFrame(emb, columns=columns)
    df.insert(0, "artifact_path", [_relative_or_name(p, data_root) for p in all_paths])
    df.to_csv(output_csv, index=False)
    print(f"Saved embeddings for {len(df)} artifacts to: {output_csv}")

    if bool(args.interp_file_a) != bool(args.interp_file_b):
        raise ValueError("Provide both --interp-file-a and --interp-file-b, or neither.")

    if args.interp_file_a and args.interp_file_b:
        idx_a = _resolve_embedding_index(args.interp_file_a, all_paths, data_root)
        idx_b = _resolve_embedding_index(args.interp_file_b, all_paths, data_root)

        z_a = emb[idx_a]
        z_b = emb[idx_b]

        interp_outdir = Path(args.interp_outdir) if args.interp_outdir else output_csv.parent / "interpolation"
        frames = linear_interpolate_embeddings(
            model=model,
            z_start=z_a,
            z_end=z_b,
            steps=args.interp_steps,
            out_dir=interp_outdir,
            file_prefix=args.interp_prefix,
            device=device,
        )
        print(f"Saved {len(frames)} interpolation frames to: {interp_outdir}")


if __name__ == "__main__":
    main()
