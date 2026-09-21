#!/usr/bin/env python3
"""
Example script demonstrating how to use embeddings from the database for analysis.

This shows common patterns for:
- Loading embeddings as numpy arrays
- Computing distances in embedding space
- Analyzing trajectories across generations
- Comparing embedding space vs parameter space

Usage:
    python scripts/example_embedding_analysis.py
"""

import sqlite3
import json
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.spatial.distance import euclidean, cosine


def load_artifacts_with_embeddings(db_path: str, table_name: str) -> pd.DataFrame:
    """
    Load all artifacts from a task table with embeddings as numpy arrays.

    Args:
        db_path: Path to SQLite database
        table_name: Name of table (aes_task, eng_task, or avg_task)

    Returns:
        DataFrame with all columns plus 'embedding_array' (numpy array)
    """
    conn = sqlite3.connect(db_path)
    df = pd.read_sql(f"SELECT * FROM {table_name}", conn)
    conn.close()

    # Convert JSON embeddings to numpy arrays
    df['embedding_array'] = df['embedding'].apply(lambda x: np.array(json.loads(x)))

    return df


def compute_embedding_distance(emb1: np.ndarray, emb2: np.ndarray, metric='euclidean') -> float:
    """
    Compute distance between two embeddings.

    Args:
        emb1, emb2: Embedding vectors
        metric: 'euclidean' or 'cosine'

    Returns:
        Distance value
    """
    if metric == 'euclidean':
        return euclidean(emb1, emb2)
    elif metric == 'cosine':
        return cosine(emb1, emb2)
    else:
        raise ValueError(f"Unknown metric: {metric}")


def compute_parameter_distance(row1: pd.Series, row2: pd.Series) -> float:
    """
    Compute Euclidean distance in 5D parameter space.

    Args:
        row1, row2: DataFrame rows with d1-d5 columns

    Returns:
        Euclidean distance
    """
    params1 = np.array([row1['d1'], row1['d2'], row1['d3'], row1['d4'], row1['d5']])
    params2 = np.array([row2['d1'], row2['d2'], row2['d3'], row2['d4'], row2['d5']])
    return euclidean(params1, params2)


def analyze_transmission_chain(df: pd.DataFrame, chain_id: str):
    """
    Analyze how artifacts evolved in a transmission chain.

    Args:
        df: DataFrame with artifacts
        chain_id: Transmission chain identifier
    """
    # Filter to specific chain
    chain_df = df[df['chain'] == chain_id].sort_values('gen')

    print(f"\nTransmission Chain: {chain_id}")
    print("="*80)
    print(f"Artifacts: {len(chain_df)}")
    print(f"Generations: {chain_df['gen'].unique()}")

    # Analyze generation-to-generation changes
    for gen in sorted(chain_df['gen'].unique())[1:]:
        gen_artifacts = chain_df[chain_df['gen'] == gen]
        prev_gen_artifacts = chain_df[chain_df['gen'] == gen-1]

        print(f"\nGeneration {gen-1} → {gen}:")

        for _, artifact in gen_artifacts.iterrows():
            # Find parents
            parent_ids = []
            if pd.notna(artifact.get('par1')):
                parent_ids.append(artifact['par1'])
            if pd.notna(artifact.get('par2')):
                parent_ids.append(artifact['par2'])
            if pd.notna(artifact.get('par3')):
                parent_ids.append(artifact['par3'])

            print(f"  {artifact['id']} (parents: {parent_ids})")

            # Compute distances to parents in both spaces
            for parent_id in parent_ids:
                parent = df[df['id'] == parent_id]
                if len(parent) == 0:
                    continue
                parent = parent.iloc[0]

                emb_dist = compute_embedding_distance(
                    artifact['embedding_array'],
                    parent['embedding_array']
                )
                param_dist = compute_parameter_distance(artifact, parent)

                print(f"    → {parent_id}: "
                      f"embedding_dist={emb_dist:.4f}, "
                      f"param_dist={param_dist:.4f}")


def example_trajectory_analysis():
    """
    Main example demonstrating trajectory analysis.
    """
    db_path = "data/chain_data/GAUK_artifacts_ALL.db"

    print("\n" + "="*80)
    print("EXAMPLE: Loading AES task artifacts with embeddings")
    print("="*80)

    df_aes = load_artifacts_with_embeddings(db_path, 'aes_task')

    print(f"\nLoaded {len(df_aes)} artifacts")
    print(f"Embedding dimensions: {len(df_aes.iloc[0]['embedding_array'])}")
    print(f"Available chains: {df_aes['chain'].unique()[:5]}...")

    # Analyze one transmission chain
    sample_chain = df_aes[df_aes['gen'].notna()]['chain'].iloc[0]
    analyze_transmission_chain(df_aes, sample_chain)

    print("\n" + "="*80)
    print("EXAMPLE: Embedding space statistics")
    print("="*80)

    # Stack all embeddings into matrix
    embeddings_matrix = np.vstack(df_aes['embedding_array'].values)
    print(f"\nEmbeddings matrix shape: {embeddings_matrix.shape}")
    print(f"Mean embedding value: {embeddings_matrix.mean():.4f}")
    print(f"Std embedding value: {embeddings_matrix.std():.4f}")

    # Compute pairwise distances (sample for efficiency)
    sample_size = min(100, len(df_aes))
    sample_indices = np.random.choice(len(df_aes), sample_size, replace=False)
    sample_embeddings = embeddings_matrix[sample_indices]

    print(f"\nComputing pairwise distances for {sample_size} artifacts...")
    distances = []
    for i in range(len(sample_embeddings)):
        for j in range(i+1, len(sample_embeddings)):
            dist = euclidean(sample_embeddings[i], sample_embeddings[j])
            distances.append(dist)

    print(f"Mean pairwise distance: {np.mean(distances):.4f}")
    print(f"Median pairwise distance: {np.median(distances):.4f}")
    print(f"Min/Max distance: {np.min(distances):.4f} / {np.max(distances):.4f}")

    print("\n" + "="*80)
    print("EXAMPLE: Parent-offspring distances")
    print("="*80)

    # Analyze parent-offspring relationships
    offspring_with_parents = df_aes[df_aes['par1'].notna()]

    embedding_dists = []
    param_dists = []

    for _, offspring in offspring_with_parents.iterrows():
        parent_id = offspring['par1']
        parent = df_aes[df_aes['id'] == parent_id]

        if len(parent) == 0:
            continue
        parent = parent.iloc[0]

        emb_dist = compute_embedding_distance(
            offspring['embedding_array'],
            parent['embedding_array']
        )
        param_dist = compute_parameter_distance(offspring, parent)

        embedding_dists.append(emb_dist)
        param_dists.append(param_dist)

    print(f"\nAnalyzed {len(embedding_dists)} parent-offspring pairs")
    print(f"\nEmbedding space distances:")
    print(f"  Mean: {np.mean(embedding_dists):.4f}")
    print(f"  Median: {np.median(embedding_dists):.4f}")
    print(f"  Std: {np.std(embedding_dists):.4f}")

    print(f"\nParameter space distances:")
    print(f"  Mean: {np.mean(param_dists):.4f}")
    print(f"  Median: {np.median(param_dists):.4f}")
    print(f"  Std: {np.std(param_dists):.4f}")

    print(f"\nCorrelation between embedding and parameter distances: "
          f"{np.corrcoef(embedding_dists, param_dists)[0,1]:.4f}")

    print("\n" + "="*80)
    print("✓ Example analysis complete!")
    print("="*80)
    print("\nNext steps:")
    print("  - Use embeddings for trajectory analysis across generations")
    print("  - Compute attractor positions in embedding space")
    print("  - Visualize embedding space with UMAP/t-SNE")
    print("  - Compare convergence dynamics across tasks/populations")
    print("="*80)


if __name__ == "__main__":
    example_trajectory_analysis()
