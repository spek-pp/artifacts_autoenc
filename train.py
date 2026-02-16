from __future__ import annotations

import argparse
import csv
from contextlib import nullcontext
from pathlib import Path
from typing import Dict

import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader
from tqdm import tqdm

from morphospace_vae.data import STLPointCloudDataset
from morphospace_vae.losses import vae_loss
from morphospace_vae.models import PointNetFoldingVAE
from morphospace_vae.utils import KLBetaScheduler, resolve_device, save_checkpoint, seed_worker, set_seed
from morphospace_vae.utils.io import save_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train PointNet+FoldingNet VAE on STL artifacts.")
    parser.add_argument("--train-dir", type=str, required=True, help="Directory containing synthetic training STL files.")
    parser.add_argument("--val-dir", type=str, default=None, help="Optional validation STL directory.")
    parser.add_argument("--output-dir", type=str, default="runs/morphospace_vae")

    parser.add_argument("--num-points", type=int, default=2048)
    parser.add_argument("--latent-dim", type=int, default=64)
    parser.add_argument("--encoder-channels", type=int, nargs="+", default=[64, 128, 256, 512])
    parser.add_argument("--decoder-hidden-dims", type=int, nargs="+", default=[512, 512, 256])
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--disable-bn", action="store_true", help="Disable BatchNorm in encoder.")

    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-6)
    parser.add_argument("--grad-clip-norm", type=float, default=1.0)

    parser.add_argument("--kl-schedule", choices=["monotonic", "cyclic"], default="monotonic")
    parser.add_argument("--beta-start", type=float, default=0.0)
    parser.add_argument("--beta-max", type=float, default=1.0)
    parser.add_argument("--warmup-epochs", type=int, default=50)
    parser.add_argument("--kl-cycles", type=int, default=4)
    parser.add_argument("--cycle-ramp-ratio", type=float, default=0.5)

    parser.add_argument("--jitter-std", type=float, default=0.002)
    parser.add_argument("--jitter-clip", type=float, default=0.01)
    parser.add_argument("--center", action="store_true", help="Center each sampled point cloud before training.")
    parser.add_argument("--unit-sphere-norm", action="store_true", help="Normalize each cloud to unit sphere.")

    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--max-train-files", type=int, default=None)
    parser.add_argument("--max-val-files", type=int, default=None)
    parser.add_argument("--chamfer-chunk-size", type=int, default=1024)
    parser.add_argument(
        "--cache-pointclouds",
        action="store_true",
        help="Cache sampled base point clouds to disk and reuse them across epochs.",
    )
    parser.add_argument(
        "--cache-dir",
        type=str,
        default=None,
        help="Optional cache root directory. Defaults to <data_dir>/.point_cache for each split.",
    )

    parser.add_argument("--amp", action="store_true", help="Enable mixed precision when CUDA is available.")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--save-every", type=int, default=1, help="Save periodic epoch checkpoints every N epochs.")
    return parser.parse_args()


def _autocast_context(device: torch.device, enabled: bool):
    if enabled and device.type == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.float16)
    return nullcontext()


def _make_loader(
    dataset: STLPointCloudDataset,
    batch_size: int,
    num_workers: int,
    shuffle: bool,
    seed: int,
    pin_memory: bool,
) -> DataLoader:
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False,
        worker_init_fn=seed_worker,
        generator=generator,
        persistent_workers=num_workers > 0,
    )


def run_epoch(
    model: PointNetFoldingVAE,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler | None,
    device: torch.device,
    beta: float,
    chamfer_chunk_size: int,
    grad_clip_norm: float,
    amp_enabled: bool,
) -> Dict[str, float]:
    model.train()
    totals = {"total": 0.0, "recon": 0.0, "kl": 0.0}
    seen = 0

    for batch in tqdm(loader, desc="train", leave=False):
        points = batch["points"].to(device, non_blocking=True)
        batch_size = points.shape[0]

        optimizer.zero_grad(set_to_none=True)
        with _autocast_context(device, amp_enabled):
            recon, mu, logvar, _ = model(points)
            losses = vae_loss(
                recon_points=recon,
                target_points=points,
                mu=mu,
                logvar=logvar,
                beta=beta,
                chamfer_chunk_size=chamfer_chunk_size,
            )
            loss = losses["total"]

        if scaler is not None:
            scaler.scale(loss).backward()
            if grad_clip_norm > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            if grad_clip_norm > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
            optimizer.step()

        seen += batch_size
        for key in totals:
            totals[key] += float(losses[key].detach().item()) * batch_size

    return {k: v / max(1, seen) for k, v in totals.items()}


@torch.no_grad()
def evaluate(
    model: PointNetFoldingVAE,
    loader: DataLoader,
    device: torch.device,
    beta: float,
    chamfer_chunk_size: int,
) -> Dict[str, float]:
    model.eval()
    totals = {"total": 0.0, "recon": 0.0, "kl": 0.0}
    seen = 0

    for batch in tqdm(loader, desc="val", leave=False):
        points = batch["points"].to(device, non_blocking=True)
        batch_size = points.shape[0]

        recon, mu, logvar, _ = model(points)
        losses = vae_loss(
            recon_points=recon,
            target_points=points,
            mu=mu,
            logvar=logvar,
            beta=beta,
            chamfer_chunk_size=chamfer_chunk_size,
        )

        seen += batch_size
        for key in totals:
            totals[key] += float(losses[key].detach().item()) * batch_size

    return {k: v / max(1, seen) for k, v in totals.items()}


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    checkpoints_dir = output_dir / "checkpoints"
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoints_dir.mkdir(parents=True, exist_ok=True)

    set_seed(args.seed)
    device = resolve_device(args.device)
    amp_enabled = bool(args.amp and device.type == "cuda")

    train_cache_dir = None
    if args.cache_pointclouds:
        train_cache_dir = (
            Path(args.cache_dir) / "train" if args.cache_dir else Path(args.train_dir) / ".point_cache"
        )

    train_ds = STLPointCloudDataset(
        root_dir=args.train_dir,
        num_points=args.num_points,
        train=True,
        jitter_std=args.jitter_std,
        jitter_clip=args.jitter_clip,
        max_files=args.max_train_files,
        center=args.center,
        unit_sphere_norm=args.unit_sphere_norm,
        cache_dir=train_cache_dir,
    )
    train_loader = _make_loader(
        dataset=train_ds,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        shuffle=True,
        seed=args.seed,
        pin_memory=device.type == "cuda",
    )

    val_loader = None
    if args.val_dir is not None:
        val_cache_dir = None
        if args.cache_pointclouds:
            val_cache_dir = (
                Path(args.cache_dir) / "val" if args.cache_dir else Path(args.val_dir) / ".point_cache"
            )

        val_ds = STLPointCloudDataset(
            root_dir=args.val_dir,
            num_points=args.num_points,
            train=False,
            jitter_std=0.0,
            max_files=args.max_val_files,
            center=args.center,
            unit_sphere_norm=args.unit_sphere_norm,
            cache_dir=val_cache_dir,
        )
        val_loader = _make_loader(
            dataset=val_ds,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            shuffle=False,
            seed=args.seed + 1,
            pin_memory=device.type == "cuda",
        )

    model_config = {
        "latent_dim": args.latent_dim,
        "num_points": args.num_points,
        "encoder_channels": tuple(args.encoder_channels),
        "decoder_hidden_dims": tuple(args.decoder_hidden_dims),
        "use_bn": not args.disable_bn,
        "dropout": args.dropout,
    }
    model = PointNetFoldingVAE(**model_config).to(device)

    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)

    beta_sched = KLBetaScheduler(
        schedule_type=args.kl_schedule,
        beta_start=args.beta_start,
        beta_max=args.beta_max,
        total_epochs=args.epochs,
        warmup_epochs=args.warmup_epochs,
        cycles=args.kl_cycles,
        cycle_ramp_ratio=args.cycle_ramp_ratio,
    )

    start_epoch = 0
    best_metric = float("inf")
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt["model_state"])
        optimizer.load_state_dict(ckpt["optimizer_state"])
        if scaler is not None and ckpt.get("scaler_state") is not None:
            scaler.load_state_dict(ckpt["scaler_state"])
        start_epoch = int(ckpt["epoch"]) + 1
        best_metric = float(ckpt.get("best_metric", best_metric))

    save_json(output_dir / "train_args.json", vars(args))

    metrics_path = output_dir / "metrics.csv"
    fieldnames = ["epoch", "beta", "train_total", "train_recon", "train_kl", "val_total", "val_recon", "val_kl"]
    if not metrics_path.exists() or start_epoch == 0:
        with metrics_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()

    for epoch in range(start_epoch, args.epochs):
        beta = beta_sched.beta(epoch)

        train_metrics = run_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            scaler=scaler,
            device=device,
            beta=beta,
            chamfer_chunk_size=args.chamfer_chunk_size,
            grad_clip_norm=args.grad_clip_norm,
            amp_enabled=amp_enabled,
        )

        if val_loader is not None:
            val_metrics = evaluate(
                model=model,
                loader=val_loader,
                device=device,
                beta=beta,
                chamfer_chunk_size=args.chamfer_chunk_size,
            )
            track_metric = val_metrics["total"]
        else:
            val_metrics = {"total": float("nan"), "recon": float("nan"), "kl": float("nan")}
            track_metric = train_metrics["total"]

        is_best = track_metric < best_metric
        if is_best:
            best_metric = track_metric

        payload = {
            "epoch": epoch,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scaler_state": scaler.state_dict() if scaler is not None else None,
            "best_metric": best_metric,
            "args": vars(args),
            "model_config": model_config,
        }

        save_checkpoint(checkpoints_dir / "last.pt", payload)
        if is_best:
            save_checkpoint(checkpoints_dir / "best.pt", payload)
        if args.save_every > 0 and (epoch + 1) % args.save_every == 0:
            save_checkpoint(checkpoints_dir / f"epoch_{epoch + 1:04d}.pt", payload)

        row = {
            "epoch": epoch,
            "beta": beta,
            "train_total": train_metrics["total"],
            "train_recon": train_metrics["recon"],
            "train_kl": train_metrics["kl"],
            "val_total": val_metrics["total"],
            "val_recon": val_metrics["recon"],
            "val_kl": val_metrics["kl"],
        }
        with metrics_path.open("a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writerow(row)

        print(
            f"epoch={epoch:03d} beta={beta:.4f} "
            f"train(total={train_metrics['total']:.6f}, recon={train_metrics['recon']:.6f}, kl={train_metrics['kl']:.6f}) "
            f"val(total={val_metrics['total']:.6f}, recon={val_metrics['recon']:.6f}, kl={val_metrics['kl']:.6f})"
        )

    print(f"Training complete. Best metric: {best_metric:.6f}. Artifacts saved to: {output_dir}")


if __name__ == "__main__":
    main()
