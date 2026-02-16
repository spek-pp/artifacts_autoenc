# Evaluation Workflow Guide

This project provides `evaluate.py`, a single entrypoint that runs the full
morphospace evaluation stack and writes quantitative + visual outputs.

## What it evaluates

1. Training dynamics (`metrics.csv`): best epoch and loss trends.
2. Held-out synthetic reconstruction quality.
3. Latent geometry diagnostics (PCA plots).
4. Visual input-vs-reconstruction inspections.
5. Latent interpolation smoothness (OBJ frames + strip plot).
6. Empirical transfer (if empirical STL directory is provided).
7. Empirical-vs-synthetic latent positioning diagnostics:
   nearest-neighbor distance to synthetic and group-level plots.
8. Optional factor recovery (`latent -> known synthetic parameters`) if you
   provide a parameter CSV.
9. 3D UMAP preview of empirical vs synthetic latent positions.

## Recommended command

```bash
./scripts/with_env.sh python evaluate.py \
  --checkpoint runs/full_test_v2_highres/checkpoints/best.pt \
  --synthetic-train-dir data/synthetic/train \
  --synthetic-val-dir data/synthetic/val \
  --empirical-dir data/empirical \
  --output-dir runs/full_test_v2_highres/eval \
  --batch-size 24 \
  --num-workers 8 \
  --cache-pointclouds
```

3D UMAP controls (subset preview):

```bash
--umap-max-synth 2500 \
--umap-max-empirical 1200 \
--umap-n-neighbors 40 \
--umap-min-dist 0.05
```

Interactive click-preview controls:

```bash
--umap-preview-max-points 2048 \
--umap-preview-size-px 320
```

Disable click previews:

```bash
--disable-umap-click-preview
```

## Optional factor-recovery evaluation

If you have a CSV with true synthetic generator parameters:

```bash
./scripts/with_env.sh python evaluate.py \
  --checkpoint runs/full_test_v2_highres/checkpoints/best.pt \
  --synthetic-train-dir data/synthetic/train \
  --synthetic-val-dir data/synthetic/val \
  --output-dir runs/full_test_v2_highres/eval_with_factors \
  --params-csv data/synthetic/params.csv \
  --params-key-col artifact_id \
  --param-columns ridge jaggedness width hourglass p5
```

Matching is done by normalized key (typically filename stem), so `123.stl` can
match `123` in your CSV.

## Output structure

Given `--output-dir runs/.../eval`, you get:

- `evaluation_report.json`: machine-readable summary.
- `EVALUATION_SUMMARY.md`: concise human guide with interpretation.
- `plots/`:
  - `training_curves.png`
  - `synthetic_val_recon_hist.png`
  - `synthetic_val_latent_pca.png`
  - `recon_error_compare_synth_empirical.png` (if empirical provided)
  - `latent_pca_synth_vs_empirical.png` (if empirical provided)
  - `latent_pca_synth_vs_empirical_by_group.png` (if empirical provided)
  - `nn_distance_synth_vs_empirical.png` (if empirical provided)
  - `empirical_group_nn_boxplot.png` (if empirical provided)
  - `umap3d_synth_vs_empirical.png` (if empirical provided)
  - `umap3d_empirical_by_group.png` (if empirical provided)
  - `umap3d_interactive_by_group.html` (if empirical provided)
  - `umap3d_interactive_nn_distance.html` (if empirical provided)
  - `umap3d_previews/*.png` (if click previews enabled)
- `synthetic_val/`:
  - `reconstruction_errors.csv`
  - `embeddings.csv`
- `synthetic_train/` (if provided):
  - `reconstruction_errors.csv`
  - `embeddings.csv`
- `empirical/` (if provided):
  - `reconstruction_errors.csv`
  - `embeddings.csv`
  - `proximity_to_synthetic.csv`
  - `proximity_group_summary.csv`
  - `umap3d_points.csv`
  - `umap3d_points_with_distance.csv`
- `visual/`:
  - `recon_synthetic_val/*.png` (best/random/worst recon samples)
  - `recon_empirical/*.png` (if empirical provided)
- `interpolation/`:
  - `frames_obj/interp_*.obj`
  - `interpolation_strip.png`
- `factor_recovery/` (if params CSV provided):
  - `factor_recovery_predictions.csv`
  - `factor_recovery_scatter.png`

## How to interpret

- Reconstruction (`Chamfer`) lower is better.
- Large train/val gap suggests overfitting.
- KL near zero for many epochs suggests posterior collapse.
- Smooth interpolation frames indicate a coherent continuous manifold.
- Strong factor recovery R2 indicates latent axes preserve generator semantics.
- Large empirical nearest-neighbor distances vs synthetic indicate areas where
  empirical shapes may fall outside synthetic support.
- In interactive UMAP HTML, clicking a point opens artifact metadata and a
  point-cloud thumbnail in the side panel.

## Interactive HTML + Port-forward

Serve the evaluation directory on the remote pod:

```bash
./scripts/with_env.sh python scripts/serve_eval_viewer.py \
  --dir runs/full_test_v2_highres/eval_empirical_inspect_umap3d \
  --port 8765
```

Then from your local machine:

```bash
kubectl port-forward pod/<pod-name> 8765:8765 -n <namespace>
```

Open in browser:

- `http://localhost:8765/plots/umap3d_interactive_by_group.html`
- `http://localhost:8765/plots/umap3d_interactive_nn_distance.html`

## Package for sharing

Create a minimal ZIP containing only interactive HTML previews and required
thumbnail assets:

```bash
./scripts/with_env.sh python scripts/package_umap_preview.py \
  --eval-dir runs/full_test_v3_fullset_highres/eval_empirical_inspect_clickpreview \
  --output-zip runs/full_test_v3_fullset_highres/eval_empirical_inspect_clickpreview/umap_preview_bundle.zip
```

By default, Plotly JS is inlined so recipients can open the interactive preview
without internet access.

## Publish on GitHub Pages

Prepare a static site under `docs/`:

```bash
./scripts/with_env.sh python scripts/prepare_github_pages_preview.py \
  --eval-dir runs/full_test_v3_fullset_highres/eval_empirical_inspect_clickpreview \
  --docs-dir docs \
  --site-subdir embedding_preview \
  --overwrite
```

Then:

1. Commit and push `docs/`.
2. In GitHub: `Settings -> Pages -> Build and deployment`.
3. Set `Source = Deploy from a branch`, `Branch = main`, `Folder = /docs`.
4. Share URL: `https://<user>.github.io/<repo>/embedding_preview/`.
