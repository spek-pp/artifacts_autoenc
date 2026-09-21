# Synthetic Embeddings Database

Complete mapping of synthetic artifacts from parameter space to VAE embedding space.

## Overview

This database contains embeddings for all 10,000 synthetic training artifacts, paired with their known parameter values (d1-d5). This enables interpretation of the learned embedding space and provides ground truth for parameter recovery analyses.

## Database Details

**File:** `data/synthetic/synthetic_embeddings.db`

**Table:** `synthetic_artifacts`

**Schema:**
```sql
CREATE TABLE synthetic_artifacts (
    id INTEGER PRIMARY KEY,  -- Matches STL filename (e.g., "1.stl" → id=1)
    d1 REAL,                 -- Parameter 1 (0.0-1.0)
    d2 REAL,                 -- Parameter 2 (0.0-1.0)
    d3 REAL,                 -- Parameter 3 (0.0-1.0)
    d4 REAL,                 -- Parameter 4 (0.0-1.0)
    d5 REAL,                 -- Parameter 5 (0.0-1.0)
    embedding TEXT           -- JSON array of 128 floats
)
```

**Statistics:**
- Total artifacts: 10,000
- Training set: 8,000
- Validation set: 2,000
- Embedding dimensions: 128
- Parameter range: [0.0, 1.0] for all dimensions
- Embedding range: [-2.83, 1.28]

## Generation Details

**Model:** PointNet-FoldingNet VAE
**Checkpoint:** `runs/full_test_v3_fullset_highres/checkpoints/best.pt`
**Parameters source:** `data/synthetic/synthetic_params.csv`
**Processing time:** ~45 seconds on NVIDIA A40 GPU
**Batch size:** 64

**Preprocessing:**
- Point cloud sampling: 2048 points per mesh
- Centering: Yes
- Unit sphere normalization: Yes
- Jitter: None (deterministic embeddings)

## Usage Examples

### Load database with embeddings

```python
import sqlite3
import json
import numpy as np
import pandas as pd

# Connect and load
conn = sqlite3.connect('data/synthetic/synthetic_embeddings.db')
df = pd.read_sql("SELECT * FROM synthetic_artifacts", conn)
conn.close()

# Convert embeddings to numpy arrays
df['embedding_array'] = df['embedding'].apply(lambda x: np.array(json.loads(x)))

print(f"Loaded {len(df)} synthetic artifacts")
print(f"Parameters: d1-d5, each in range [0, 1]")
print(f"Embeddings: 128-dimensional vectors")
```

### Find nearest synthetic neighbor for empirical artifact

```python
from scipy.spatial.distance import euclidean

# Assume you have an empirical embedding
empirical_embedding = ...  # 128D array

# Find nearest synthetic artifact
distances = []
for _, row in df.iterrows():
    dist = euclidean(empirical_embedding, row['embedding_array'])
    distances.append(dist)

nearest_idx = np.argmin(distances)
nearest_artifact = df.iloc[nearest_idx]

print(f"Nearest synthetic artifact: ID {nearest_artifact['id']}")
print(f"Parameters: d1={nearest_artifact['d1']:.3f}, "
      f"d2={nearest_artifact['d2']:.3f}, "
      f"d3={nearest_artifact['d3']:.3f}, "
      f"d4={nearest_artifact['d4']:.3f}, "
      f"d5={nearest_artifact['d5']:.3f}")
print(f"Distance: {distances[nearest_idx]:.4f}")
```

### Parameter recovery analysis

```python
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

# Prepare data
X = np.vstack(df['embedding_array'].values)  # Embeddings (10000 x 128)
Y = df[['d1', 'd2', 'd3', 'd4', 'd5']].values  # Parameters (10000 x 5)

# Split
X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2, random_state=42)

# Train regression model
model = LinearRegression()
model.fit(X_train, Y_train)

# Evaluate
score = model.score(X_test, Y_test)
print(f"R² score for parameter recovery: {score:.4f}")

# Predict parameters from embeddings
Y_pred = model.predict(X_test)
mae = np.abs(Y_pred - Y_test).mean(axis=0)

print("\nMean Absolute Error per parameter:")
for i, param in enumerate(['d1', 'd2', 'd3', 'd4', 'd5']):
    print(f"  {param}: {mae[i]:.4f}")
```

### Visualize embedding space colored by parameters

```python
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt

# Reduce to 2D for visualization
pca = PCA(n_components=2)
embeddings_2d = pca.fit_transform(np.vstack(df['embedding_array'].values))

# Plot colored by first parameter
fig, axes = plt.subplots(1, 5, figsize=(20, 4))

for i, param in enumerate(['d1', 'd2', 'd3', 'd4', 'd5']):
    ax = axes[i]
    scatter = ax.scatter(embeddings_2d[:, 0], embeddings_2d[:, 1],
                         c=df[param], cmap='viridis', s=1, alpha=0.5)
    ax.set_title(f'Colored by {param}')
    ax.set_xlabel('PC1')
    ax.set_ylabel('PC2')
    plt.colorbar(scatter, ax=ax)

plt.tight_layout()
plt.savefig('synthetic_embeddings_pca.png', dpi=300)
```

### Compare empirical vs synthetic distributions

```python
# Load empirical embeddings from main database
conn_emp = sqlite3.connect('data/chain_data/GAUK_artifacts_ALL.db')
df_emp = pd.read_sql("SELECT id, embedding FROM aes_task", conn_emp)
conn_emp.close()

df_emp['embedding_array'] = df_emp['embedding'].apply(lambda x: np.array(json.loads(x)))

# Create combined dataset
embeddings_synthetic = np.vstack(df['embedding_array'].values)
embeddings_empirical = np.vstack(df_emp['embedding_array'].values)

# Compute statistics
print("Synthetic artifacts:")
print(f"  Mean: {embeddings_synthetic.mean():.4f}")
print(f"  Std: {embeddings_synthetic.std():.4f}")

print("\nEmpirical artifacts:")
print(f"  Mean: {embeddings_empirical.mean():.4f}")
print(f"  Std: {embeddings_empirical.std():.4f}")

# PCA visualization
from sklearn.decomposition import PCA
pca = PCA(n_components=2)
all_embeddings = np.vstack([embeddings_synthetic, embeddings_empirical])
all_2d = pca.fit_transform(all_embeddings)

synthetic_2d = all_2d[:len(embeddings_synthetic)]
empirical_2d = all_2d[len(embeddings_synthetic):]

plt.figure(figsize=(10, 8))
plt.scatter(synthetic_2d[:, 0], synthetic_2d[:, 1],
            c='blue', s=1, alpha=0.3, label='Synthetic')
plt.scatter(empirical_2d[:, 0], empirical_2d[:, 1],
            c='red', s=10, alpha=0.5, label='Empirical')
plt.xlabel('PC1')
plt.ylabel('PC2')
plt.title('Synthetic vs Empirical Embeddings')
plt.legend()
plt.savefig('synthetic_vs_empirical_embeddings.png', dpi=300)
```

## Use Cases

1. **Embedding Space Interpretation**
   - Understand what each latent dimension encodes
   - Visualize parameter gradients in embedding space
   - Identify disentangled vs entangled dimensions

2. **Nearest Neighbor Analysis**
   - For any empirical artifact, find closest synthetic match
   - Interpret empirical designs in terms of known parameters
   - Identify whether empirical artifacts fall within synthetic training distribution

3. **Parameter Recovery**
   - Test how well parameters can be recovered from embeddings
   - Build regression models: embeddings → parameters
   - Quantify information loss in the encoding

4. **Generative Model Validation**
   - Verify that decoder can reconstruct synthetic shapes accurately
   - Check embedding space smoothness via interpolation
   - Assess coverage of parameter space in embedding space

5. **Transfer Learning Analysis**
   - Compare empirical vs synthetic embedding distributions
   - Identify regions of parameter space explored by participants
   - Detect out-of-distribution empirical artifacts

## Files

- **Database:** [data/synthetic/synthetic_embeddings.db](../data/synthetic/synthetic_embeddings.db)
- **Generation script:** [scripts/create_synthetic_embeddings_db.py](../scripts/create_synthetic_embeddings_db.py)
- **Parameters CSV:** [data/synthetic/synthetic_params.csv](../data/synthetic/synthetic_params.csv)
- **Model checkpoint:** [runs/full_test_v3_fullset_highres/checkpoints/best.pt](../runs/full_test_v3_fullset_highres/checkpoints/best.pt)

## Regenerating the Database

If you need to regenerate with different settings:

```bash
source .venv/bin/activate

python scripts/create_synthetic_embeddings_db.py \
    --checkpoint runs/full_test_v3_fullset_highres/checkpoints/best.pt \
    --synthetic-dir data/synthetic \
    --params-csv data/synthetic/synthetic_params.csv \
    --output-db data/synthetic/synthetic_embeddings.db \
    --batch-size 64 \
    --device cuda
```

**Options:**
- `--batch-size`: Larger = faster but more GPU memory (default: 32)
- `--device`: `cuda` or `cpu` (default: auto-detect)

**Processing time:**
- GPU (A40): ~45 seconds for 10,000 artifacts
- CPU: ~10-15 minutes estimated

## Data Integrity

✓ All 10,000 STL files successfully embedded
✓ All parameters matched correctly from CSV
✓ All embeddings are 128-dimensional
✓ No missing or null values
✓ Parameter coverage: full [0, 1] range for all 5 dimensions
✓ Embeddings validated against model outputs

---

**Created:** 2026-04-15
**Model:** PointNet-FoldingNet VAE (128D latent space)
**Training run:** `full_test_v3_fullset_highres`
