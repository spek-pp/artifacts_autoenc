# Artifacts Geom: PointNet-FoldingNet VAE Morphospace

PyTorch implementation of a **3D variational autoencoder** for canonically aligned STL artifacts.

## Design choices for your experiment

- Encoder: PointNet-style shared-MLP + global max-pool.
- No alignment module: **T-Net is intentionally omitted**.
- Decoder: FoldingNet-style two-stage folding decoder.
- Latent space: Gaussian VAE with KL annealing (`monotonic` or `cyclic`).
- Data augmentation: **no rotations**. Optional coordinate jitter only.

## Environment setup

This repo includes `scripts/with_env.sh`, which:

1. Activates `conda base`.
2. Creates/activates local `.venv`.
3. Runs the command inside that environment.

Install dependencies:

```bash
./scripts/with_env.sh python -m pip install -r requirements.txt
```

## Data layout

Use any directory structure; files are found recursively.

Example:

```text
data/
  synthetic_train/
    a.stl
    b.stl
  synthetic_val/
    c.stl
  empirical/
    h1.stl
    h2.stl
```

## Random train/val split utility

Move a random subset from train into val:

```bash
./scripts/with_env.sh python scripts/split_train_val.py \
  --train-dir data/synthetic/train \
  --val-dir data/synthetic/val \
  --val-ratio 0.2 \
  --seed 42
```

- Files selected for validation are moved to `val`.
- Non-selected files remain in `train`.
- Selection is random but reproducible via `--seed`.
- You can split by ratio (`--val-ratio 0.2`) or exact count (`--val-count 200`).

## Training

```bash
./scripts/with_env.sh python train.py \
  --train-dir data/synthetic_train \
  --val-dir data/synthetic_val \
  --output-dir runs/morphospace_vae \
  --num-points 2048 \
  --latent-dim 64 \
  --epochs 200 \
  --batch-size 16 \
  --kl-schedule cyclic \
  --beta-max 1.0 \
  --jitter-std 0.002
```

Important defaults:

- Rotation augmentation: not implemented by design.
- Point clouds are sampled from STL surfaces on-the-fly by default (fresh random surface points over time).
- Jitter: enabled in training by `--jitter-std`; disabled for validation.
- Optional disk cache: add `--cache-pointclouds` (and optionally `--cache-dir`) to reuse sampled point clouds each epoch.
- Checkpoints: `runs/morphospace_vae/checkpoints/{last.pt,best.pt,epoch_XXXX.pt}`
- Logs: `runs/morphospace_vae/metrics.csv`

## Analyze empirical artifacts

Embeds artifacts into latent vectors and writes CSV.

```bash
./scripts/with_env.sh python analyze.py \
  --data-dir data/empirical \
  --checkpoint runs/morphospace_vae/checkpoints/best.pt \
  --output-csv runs/morphospace_vae/empirical_embeddings.csv \
  --embedding-mode mu \
  --cache-pointclouds
```

Output columns:

- `artifact_path`
- `z0 ... z{latent_dim-1}`

## Latent interpolation helper

`analyze.py` can also decode linear interpolation frames between two embedded artifacts:

```bash
./scripts/with_env.sh python analyze.py \
  --data-dir data/empirical \
  --checkpoint runs/morphospace_vae/checkpoints/best.pt \
  --output-csv runs/morphospace_vae/empirical_embeddings.csv \
  --interp-file-a artifact_A.stl \
  --interp-file-b artifact_B.stl \
  --interp-steps 20 \
  --interp-outdir runs/morphospace_vae/interp_frames
```

Frames are saved as OBJ point clouds (`v x y z` vertices only).

## Comprehensive evaluation

Run the full evaluation pipeline (metrics + plots + visual recon inspections):

```bash
./scripts/with_env.sh python evaluate.py \
  --checkpoint runs/full_test_v2_highres/checkpoints/best.pt \
  --synthetic-train-dir data/synthetic/train \
  --synthetic-val-dir data/synthetic/val \
  --empirical-dir data/empirical \
  --output-dir runs/full_test_v2_highres/eval \
  --cache-pointclouds
```

Detailed guide and interpretation notes are in `EVALUATION.md`.
This includes empirical-vs-synthetic latent overlap plots and per-empirical
distance-to-synthetic diagnostics, plus optional 3D UMAP previews with
interactive click-to-thumbnail inspection.

For sharing with collaborators, package only the interactive preview assets:

```bash
./scripts/with_env.sh python scripts/package_umap_preview.py \
  --eval-dir runs/full_test_v3_fullset_highres/eval_empirical_inspect_clickpreview
```

To publish as a static GitHub Pages site:

```bash
./scripts/with_env.sh python scripts/prepare_github_pages_preview.py \
  --eval-dir runs/full_test_v3_fullset_highres/eval_empirical_inspect_clickpreview \
  --docs-dir docs \
  --site-subdir embedding_preview \
  --overwrite
```

## Tests

Run smoke tests:

```bash
./scripts/with_env.sh pytest -q
```

## Notes for large-scale training

- Start with a subset (`--max-train-files`) for throughput and sanity checks.
- Increase `--num-workers` to match your pod CPU availability.
- Tune `--batch-size` and `--chamfer-chunk-size` to avoid GPU memory issues.
- Use `--kl-schedule cyclic` if posterior collapse appears early.
