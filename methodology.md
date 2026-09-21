# Methodology

## 1. Research Objective and Design Constraints

This work develops a geometric variational autoencoder (VAE) to construct a
continuous morphospace for 3D artifacts generated in a cultural-evolution
transmission-chain paradigm. The methodological objective is not classification
or detection, but representation learning: we require latent embeddings that
support (i) faithful geometric reconstruction, (ii) smooth interpolation between
shapes, and (iii) statistically tractable downstream analyses of trajectories,
attractors, and distributional shifts between synthetic and empirical artifacts.

The design is constrained by a crucial property of the data-generation process:
all meshes are produced in a fixed canonical orientation. Consequently,
orientation-invariant mechanisms (e.g., spatial transformer alignment modules,
rotation augmentation) are explicitly avoided to preserve orientation-dependent
shape information relevant to the configurator parameterization.

## 2. Data Sources and Splits

### 2.1 Synthetic training corpus

The training corpus consists of procedurally generated STL meshes sampled across
a 5-dimensional continuous generator parameter space. Synthetic data provide
dense coverage of the designed morphological domain and therefore act as the
primary supervision source for learning a smooth latent geometry.

### 2.2 Empirical corpus

Empirical artifacts (participant-generated meshes) are held out from training
and embedded post hoc into the learned latent space for subsequent analyses of
cultural-evolution dynamics.

### 2.3 Split strategy

Synthetic data are partitioned into train/validation sets using randomized split
utilities (`scripts/split_train_val.py`) with either ratio-based or exact-count
validation allocation. This avoids systematic ordering artifacts and allows
validation metrics to estimate generalization to unseen synthetic shapes.

## 3. Geometry Representation and Preprocessing

### 3.1 Mesh-to-point-cloud conversion

Each STL mesh is converted to a point cloud by uniform surface sampling:

\[
X = \{x_i \in \mathbb{R}^3\}_{i=1}^{N},
\]

where \(N\) is fixed per experiment (e.g., 2048 or 4096 points). If meshes
lack faces, vertices are sampled with replacement as fallback.

### 3.2 Canonical alignment policy

Because all objects are already canonically aligned by generation, no rotational
augmentation is applied. This is a deliberate identifiability choice: the model
should encode shape as instantiated in the native coordinate frame.

### 3.3 Optional normalization and noise

The pipeline supports optional centering and unit-sphere normalization, and
optional additive Gaussian coordinate jitter during training. In high-fidelity
runs where positional precision is critical, jitter can be disabled
(`--jitter-std 0.0`), preserving exact geometry.

### 3.4 Point-cloud caching

Two sampling modes are supported:

1. On-the-fly resampling from mesh surfaces (increased coverage across epochs).
2. Disk-backed point cache (`--cache-pointclouds`) for throughput-sensitive
   experiments.

This allows explicit control of the compute/coverage tradeoff.

## 4. Model Architecture

The model is implemented in `morphospace_vae/models/pointnet_folding_vae.py`
as a VAE with a PointNet-style encoder (without T-Net) and FoldingNet-style
decoder.

### 4.1 Encoder: PointNet without spatial transformer

Given input \(X \in \mathbb{R}^{N \times 3}\), the encoder applies shared
pointwise nonlinear transforms (1x1 convolutions + ReLU, optional BatchNorm),
followed by global max pooling over points:

\[
h = \max_{i=1..N} \phi(x_i),
\]

yielding a permutation-invariant global descriptor \(h\). A global MLP maps
\(h\) to posterior parameters:

\[
\mu(x), \log \sigma^2(x) \in \mathbb{R}^d.
\]

The latent dimensionality \(d\) is configurable (`--latent-dim`; e.g., 64 or
128).

#### Rationale

- PointNet pooling gives order invariance for set-valued point clouds.
- Omitting T-Net avoids learned re-alignment that could erase
  orientation-dependent information.

### 4.2 Variational latent layer

The approximate posterior is diagonal Gaussian:

\[
q_{\phi}(z \mid x)=\mathcal{N}\left(\mu(x), \mathrm{diag}(\sigma^2(x))\right),
\]

with reparameterization:

\[
z=\mu + \sigma \odot \epsilon,\quad \epsilon \sim \mathcal{N}(0,I).
\]

### 4.3 Decoder: two-stage FoldingNet

The decoder starts from a fixed 2D seed grid
\(G=\{g_j\in\mathbb{R}^2\}_{j=1}^{N}\), concatenates each grid point with the
global latent \(z\), and applies two pointwise MLP folds:

\[
\hat{x}^{(1)}_j = f_1([g_j, z]),\quad
\hat{x}^{(2)}_j = f_2([\hat{x}^{(1)}_j, g_j, z]),
\]

where \(\hat{x}^{(2)}_j \in \mathbb{R}^3\) are final reconstructed points.

#### Rationale

- Folding from a 2D template encourages smooth, coherent surfaces.
- Two-stage refinement increases expressive capacity without voxelization.

## 5. Training Objective

Training minimizes a beta-VAE objective:

\[
\mathcal{L} = \mathcal{L}_{\text{recon}} + \beta \, \mathcal{L}_{\text{KL}}.
\]

### 5.1 Reconstruction term: symmetric Chamfer distance

For target cloud \(X\) and reconstruction \(\hat{X}\):

\[
\mathrm{CD}(X,\hat{X})=
\frac{1}{|X|}\sum_{x\in X}\min_{\hat{x}\in \hat{X}}\|x-\hat{x}\|_2^2
+
\frac{1}{|\hat{X}|}\sum_{\hat{x}\in \hat{X}}\min_{x\in X}\|\hat{x}-x\|_2^2.
\]

Chamfer computation is chunked (`--chamfer-chunk-size`) for memory control.

### 5.2 Latent regularization: KL to standard normal prior

\[
\mathcal{L}_{\text{KL}} =
\mathrm{KL}\!\left(q_{\phi}(z|x)\,\|\,p(z)\right),
\quad p(z)=\mathcal{N}(0,I).
\]

This regularizes the aggregated latent distribution toward a simple isotropic
Gaussian, improving interpolation smoothness and generative sample validity.

## 6. KL Annealing and Optimization

### 6.1 KL schedule

The framework implements:

1. Monotonic annealing (linear warmup).
2. Cyclic annealing (repeated ramp-and-hold cycles).

Cyclic schedules are used to mitigate posterior collapse by periodically
reducing KL pressure early in each cycle.

### 6.2 Optimizer and numerical settings

- Optimizer: AdamW (`lr`, `weight_decay` configurable).
- Optional AMP (`--amp`) on CUDA.
- Gradient clipping (`--grad-clip-norm`).
- Checkpointing: `last.pt`, `best.pt`, and periodic epoch snapshots.
- Full run metadata written to `train_args.json` and `metrics.csv`.

## 7. Embedding Extraction for Downstream Analysis

Empirical and synthetic artifacts are embedded using `analyze.py` or
`evaluate.py` with two modes:

1. `--embedding-mode mu`: deterministic point estimate \(\mu(x)\), preferred
   for stable statistical analyses (trajectory fitting, clustering, distance
   comparisons).
2. `--embedding-mode sample`: stochastic draws from \(q(z|x)\), useful for
   uncertainty-aware analyses.

Embeddings are exported as tabular vectors (`z0...z{d-1}`), enabling direct
integration with statistical workflows.

## 8. Latent-Space Geometry and Interpretation

The learned latent representation has three mathematically distinct aspects:

1. **Coordinate domain:** latent vectors live in Euclidean \(\mathbb{R}^d\).
2. **Probability model:** a Gaussian prior \(p(z)=\mathcal{N}(0,I)\) defines
   the regularization geometry.
3. **Decoded shape manifold:** the decoder map \(f_\theta:\mathbb{R}^d \to
   \mathbb{R}^{N\times 3}\) is nonlinear, so geometric relations in shape space
   are generally non-Euclidean even when latent coordinates are Euclidean.

Hence, latent linear interpolation is a modeling approximation that is
empirically validated through reconstruction and interpolation diagnostics rather
than assumed a priori.

## 9. Evaluation Protocol (for model adequacy)

The evaluation stack (`evaluate.py`) reports:

1. Training dynamics and best-epoch selection.
2. Synthetic holdout reconstruction statistics.
3. Latent diagnostics (PCA; optional UMAP projections).
4. Interpolation smoothness (decoded OBJ sequences).
5. Empirical-vs-synthetic proximity metrics:
   nearest-neighbor latent distance, percentile positioning, and
   Mahalanobis-style diagnostics.
6. Optional factor-recovery regression from latent coordinates to known
   generator parameters.

These diagnostics jointly assess reconstruction fidelity, latent smoothness, and
transfer validity to empirical data.

## 10. Methodological Fit to Study Goals

Architectural decisions were selected to match research needs:

1. Canonical-orientation-sensitive learning (no T-Net, no rotation aug).
2. Continuous latent morphospace for trajectory analysis.
3. Variational regularization for smooth interpolation and sampling.
4. Point-cloud geometry losses compatible with unordered mesh samples.
5. Explicit support for exporting deterministic or uncertainty-aware embeddings
   for downstream cognitive-space/statistical analyses.

## 11. Limitations

Key methodological limitations:

1. Chamfer distance may underweight local density mismatches and very fine
   geometric detail.
2. VAE regularization improves smoothness but does not guarantee disentangled
   latent axes.
3. The method is variational in latent variables, not fully Bayesian over
   network weights.
4. Fixed point-count decoding may constrain reconstruction of extreme topology
   variation.

## 12. Reproducibility

All model, training, and evaluation behaviors are controlled by command-line
arguments and serialized run metadata. Core implementation components:

- Training: `train.py`
- Embedding export: `analyze.py`
- Evaluation: `evaluate.py`
- Data loading/sampling: `morphospace_vae/data/stl_dataset.py`
- Model definition: `morphospace_vae/models/pointnet_folding_vae.py`
- Losses: `morphospace_vae/losses.py`
- KL schedules: `morphospace_vae/utils/schedulers.py`

This modular structure supports transparent ablation, hyperparameter auditing,
and reproducible downstream analyses.
