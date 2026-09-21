# Adding VAE Embeddings to Database - Summary

## What Was Done

Successfully added 128-dimensional VAE embeddings from the trained autoencoder to the GAUK artifacts database, pairing each empirical artifact's geometric embedding with its experimental metadata.

## Files Modified/Created

### Database
- **Modified**: `data/chain_data/GAUK_artifacts_ALL.db`
  - Added `embedding` column (TEXT/JSON) to all three tables
  - All 600 artifacts now have embeddings paired with metadata

- **Backup**: `data/chain_data/GAUK_artifacts_ALL.db.backup`
  - Original database preserved

### Scripts Created
1. **`scripts/add_embeddings_to_db.py`**
   - Reads embeddings from CSV
   - Adds `embedding` column to database tables
   - Updates all artifacts with their embeddings as JSON
   - Includes validation and dry-run mode

2. **`scripts/example_embedding_analysis.py`**
   - Demonstrates how to use embeddings in analysis
   - Shows loading, distance computation, trajectory analysis
   - Example output comparing embedding vs parameter space

## Database Schema Changes

Each table (`aes_task`, `eng_task`, `avg_task`) now has:

```sql
-- New column added
embedding TEXT  -- JSON array of 128 floats
```

Example row:
```
id: AB3
d1-d5: [0.82, 0.60, 0.52, 0.25, 0.31]  -- Original parameters
embedding: [0.55097, 0.15709, ..., 0.43911]  -- 128D VAE latent vector
```

## Data Summary

| Table     | Rows | Embeddings Added |
|-----------|------|------------------|
| aes_task  | 238  | 238 ✓            |
| eng_task  | 240  | 240 ✓            |
| avg_task  | 122  | 122 ✓            |
| **Total** | 600  | **600** ✓        |

All artifacts successfully matched between database and embedding CSV.

## How to Use Embeddings in Analysis

### Load artifacts with embeddings

```python
import sqlite3
import json
import numpy as np
import pandas as pd

# Connect and load
conn = sqlite3.connect('data/chain_data/GAUK_artifacts_ALL.db')
df = pd.read_sql("SELECT * FROM aes_task", conn)
conn.close()

# Convert JSON to numpy arrays
df['embedding_array'] = df['embedding'].apply(lambda x: np.array(json.loads(x)))

# Now you have both metadata and embeddings
# df['id'], df['d1'-'d5'], df['gen'], df['chain'], df['embedding_array']
```

### Compute distances in embedding space

```python
from scipy.spatial.distance import euclidean

# Distance between two artifacts
artifact_1 = df[df['id'] == 'AB3'].iloc[0]
artifact_2 = df[df['id'] == 'AI3'].iloc[0]

embedding_dist = euclidean(
    artifact_1['embedding_array'],
    artifact_2['embedding_array']
)
```

### Analyze transmission chains

```python
# Get artifacts from a specific chain, sorted by generation
chain_df = df[df['chain'] == '2024-11-08_p2s20'].sort_values('gen')

# Compute parent-offspring distances
for _, offspring in chain_df.iterrows():
    parent_id = offspring['par1']
    parent = df[df['id'] == parent_id].iloc[0]

    dist = euclidean(
        offspring['embedding_array'],
        parent['embedding_array']
    )
    print(f"{parent_id} → {offspring['id']}: distance = {dist:.4f}")
```

### Create embedding matrix for analysis

```python
# Stack all embeddings into matrix (N x 128)
embedding_matrix = np.vstack(df['embedding_array'].values)

# Now you can use standard matrix operations:
# - PCA, UMAP, t-SNE for visualization
# - Clustering (k-means, hierarchical)
# - Distance matrices for all pairs
# - Regression from embeddings to outcomes
```

## Key Insights from Example Analysis

Running `scripts/example_embedding_analysis.py` reveals:

- **Embedding space structure**:
  - Mean pairwise distance: ~2.48
  - Parent-offspring distance: ~2.30 (mean)

- **Correlation with parameter space**:
  - Embedding vs parameter distances: r = 0.69
  - Embeddings capture additional geometric structure beyond 5D parameters

- **Transmission dynamics visible**:
  - Can track how artifacts move through embedding space across generations
  - Some offspring stay close to parents (dist < 0.5), others diverge (dist > 3.0)

## Design Rationale

### Why Single JSON Column?

We chose to store embeddings as a single JSON column rather than 128 separate columns because:

1. **Semantic correctness**: An embedding is a single 128D vector, not 128 independent values
2. **Easier to work with**: In analysis, you always want the full vector
3. **Cleaner schema**: Avoids bloating tables with 128 extra columns
4. **Flexibility**: Easy to change embedding dimensions if model is retrained

### Storage Format

Embeddings are stored as JSON arrays:
```json
[0.55097073, 0.15708944, 0.1557731, ..., 0.43910664]
```

This is:
- Human-readable
- Easy to parse (`json.loads()`)
- Compatible with all SQLite clients
- Small overhead (~1-2KB per embedding)

## Next Steps for Analysis

With embeddings now in the database, you can:

1. **Trajectory Analysis**
   - Track artifact evolution through embedding space across generations
   - Identify attractors in embedding space
   - Compare convergence patterns across tasks/populations

2. **Cultural Evolution Dynamics**
   - Compute transmission fidelity (parent-offspring distances)
   - Identify innovation vs copying behavior
   - Analyze selection effects in embedding space

3. **Cross-Task Comparison**
   - Compare AES, ENG, AVG trajectories
   - Test if tasks converge to different regions of morphospace
   - Examine cross-cultural differences in embedding space

4. **Integration with Statistical Models**
   - Use embeddings as predictors in regression models
   - Hierarchical models with embedding distances
   - Bayesian attractor estimation in embedding space

## Files Reference

- **Database**: [data/chain_data/GAUK_artifacts_ALL.db](../data/chain_data/GAUK_artifacts_ALL.db)
- **Backup**: [data/chain_data/GAUK_artifacts_ALL.db.backup](../data/chain_data/GAUK_artifacts_ALL.db.backup)
- **Embeddings CSV**: [runs/full_test_v3_fullset_highres/eval_empirical_inspect/empirical/embeddings.csv](../runs/full_test_v3_fullset_highres/eval_empirical_inspect/empirical/embeddings.csv)
- **Update Script**: [scripts/add_embeddings_to_db.py](../scripts/add_embeddings_to_db.py)
- **Example Analysis**: [scripts/example_embedding_analysis.py](../scripts/example_embedding_analysis.py)

## Validation

All 600 artifacts successfully updated:
- ✓ All embeddings are 128-dimensional
- ✓ All embeddings are valid float arrays
- ✓ Perfect 1:1 match between database IDs and embedding CSV
- ✓ No NULL embeddings
- ✓ Backup created successfully

---

**Date**: 2026-04-15
**Model**: PointNet-FoldingNet VAE (128D latent space)
**Training run**: `full_test_v3_fullset_highres`
