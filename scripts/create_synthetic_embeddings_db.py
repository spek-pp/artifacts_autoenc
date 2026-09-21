#!/usr/bin/env python3
"""
Generate embeddings for all synthetic artifacts and create a database.

This script:
1. Loads the trained VAE model
2. Processes all synthetic STL files (train + val)
3. Generates embeddings for each artifact
4. Matches with parameters from synthetic_params.csv
5. Creates a new SQLite database with id, d1-d5, and embeddings

Usage:
    python scripts/create_synthetic_embeddings_db.py \
        --checkpoint runs/full_test_v3_fullset_highres/checkpoints/best.pt \
        --synthetic-dir data/synthetic \
        --params-csv data/synthetic/synthetic_params.csv \
        --output-db data/synthetic/synthetic_embeddings.db \
        --batch-size 32
"""

import argparse
import sqlite3
import json
import torch
import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm
from typing import Dict, List

# Import model and data utilities from the project
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from morphospace_vae.models import PointNetFoldingVAE
from morphospace_vae.data import STLPointCloudDataset
from torch.utils.data import DataLoader


def load_model(checkpoint_path: str, device: torch.device):
    """
    Load trained VAE model from checkpoint.

    Args:
        checkpoint_path: Path to model checkpoint
        device: Device to load model on

    Returns:
        Tuple of (model, config)
    """
    print(f"Loading model from: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device)

    # Get model config from checkpoint
    model_config = checkpoint.get('model_config')
    if model_config is None:
        # Fallback to args format
        args = checkpoint.get('args', {})
        model_config = {
            "latent_dim": int(args.get("latent_dim", 128)),
            "num_points": int(args.get("num_points", 2048)),
            "encoder_channels": tuple(args.get("encoder_channels", [64, 128, 256, 512])),
            "decoder_hidden_dims": tuple(args.get("decoder_hidden_dims", [512, 512, 256])),
            "use_bn": not bool(args.get("disable_bn", False)),
            "dropout": float(args.get("dropout", 0.1)),
        }

    # Create model
    model = PointNetFoldingVAE(**model_config)
    model.to(device)

    # Load weights
    model.load_state_dict(checkpoint['model_state'])
    model.eval()

    print(f"Model loaded: {model_config.get('latent_dim', 128)}D latent space")
    return model, model_config


def load_parameters_csv(params_csv_path: str) -> pd.DataFrame:
    """
    Load synthetic parameters CSV.

    Args:
        params_csv_path: Path to synthetic_params.csv

    Returns:
        DataFrame with id and param1-param5 columns
    """
    print(f"Loading parameters from: {params_csv_path}")
    df = pd.read_csv(params_csv_path)

    # Rename param1-param5 to d1-d5
    df = df.rename(columns={
        'param1': 'd1',
        'param2': 'd2',
        'param3': 'd3',
        'param4': 'd4',
        'param5': 'd5'
    })

    print(f"Loaded {len(df)} parameter sets")
    return df


def find_all_stl_files(synthetic_dir: Path) -> List[Path]:
    """
    Find all STL files in synthetic directory (train and val).

    Args:
        synthetic_dir: Root synthetic data directory

    Returns:
        List of STL file paths
    """
    stl_files = []

    # Search in train and val subdirectories
    for subdir in ['train', 'val']:
        subdir_path = synthetic_dir / subdir
        if subdir_path.exists():
            stl_files.extend(list(subdir_path.glob('*.stl')))

    print(f"Found {len(stl_files)} STL files")
    return stl_files


def extract_id_from_path(stl_path: Path) -> int:
    """
    Extract artifact ID from STL filename.

    Args:
        stl_path: Path like "train/1234.stl"

    Returns:
        Artifact ID (e.g., 1234)
    """
    return int(stl_path.stem)


def generate_embeddings_batch(
    model: PointNetFoldingVAE,
    synthetic_dir: Path,
    num_points: int,
    batch_size: int,
    device: torch.device,
    center: bool = True,
    unit_sphere_norm: bool = True
) -> Dict[int, np.ndarray]:
    """
    Generate embeddings for all STL files in synthetic directory.

    Args:
        model: Trained VAE model
        synthetic_dir: Root directory containing train/ and val/
        num_points: Number of points to sample from each mesh
        batch_size: Batch size for processing
        device: Device to run on
        center: Whether to center point clouds
        unit_sphere_norm: Whether to normalize to unit sphere

    Returns:
        Dict mapping artifact_id to embedding vector
    """
    print(f"\nGenerating embeddings for synthetic artifacts...")
    print(f"Batch size: {batch_size}, Device: {device}")

    # Process train and val separately
    embeddings_dict = {}

    for subdir_name in ['train', 'val']:
        subdir = synthetic_dir / subdir_name
        if not subdir.exists():
            print(f"Skipping {subdir_name} (not found)")
            continue

        print(f"\nProcessing {subdir_name}...")

        # Create dataset
        dataset = STLPointCloudDataset(
            root_dir=str(subdir),
            num_points=num_points,
            center=center,
            unit_sphere_norm=unit_sphere_norm,
            jitter_std=0.0,  # No jitter for embedding extraction
            cache_dir=None
        )

        print(f"  Found {len(dataset)} STL files")

        # Create dataloader
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=4,
            pin_memory=True if device.type == 'cuda' else False
        )

        # Generate embeddings
        with torch.no_grad():
            for batch_data in tqdm(dataloader, desc=f"  {subdir_name}"):
                points = batch_data['points'].to(device)
                file_paths = batch_data['path']

                # Get embeddings (mu of posterior)
                mu, logvar = model.encode(points)

                # Convert to numpy and store
                mu_np = mu.cpu().numpy()

                for i, file_path in enumerate(file_paths):
                    artifact_id = extract_id_from_path(Path(file_path))
                    embeddings_dict[artifact_id] = mu_np[i]

    print(f"\nGenerated {len(embeddings_dict)} total embeddings")
    return embeddings_dict


def create_database(
    output_db_path: str,
    params_df: pd.DataFrame,
    embeddings_dict: Dict[int, np.ndarray]
):
    """
    Create SQLite database with id, d1-d5, and embeddings.

    Args:
        output_db_path: Path to output database
        params_df: DataFrame with id and d1-d5 columns
        embeddings_dict: Dict mapping id to embedding vector
    """
    print(f"\nCreating database: {output_db_path}")

    # Create connection
    conn = sqlite3.connect(output_db_path)
    cursor = conn.cursor()

    # Create table
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS synthetic_artifacts (
            id INTEGER PRIMARY KEY,
            d1 REAL,
            d2 REAL,
            d3 REAL,
            d4 REAL,
            d5 REAL,
            embedding TEXT
        )
    ''')

    # Insert data
    inserted_count = 0
    missing_count = 0

    for _, row in tqdm(params_df.iterrows(), total=len(params_df), desc="Inserting rows"):
        artifact_id = int(row['id'])

        # Check if we have embedding for this ID
        if artifact_id not in embeddings_dict:
            missing_count += 1
            continue

        # Get embedding and convert to JSON
        embedding = embeddings_dict[artifact_id]
        embedding_json = json.dumps(embedding.tolist())

        # Insert row
        cursor.execute('''
            INSERT OR REPLACE INTO synthetic_artifacts (id, d1, d2, d3, d4, d5, embedding)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        ''', (
            artifact_id,
            float(row['d1']),
            float(row['d2']),
            float(row['d3']),
            float(row['d4']),
            float(row['d5']),
            embedding_json
        ))
        inserted_count += 1

    conn.commit()
    conn.close()

    print(f"Database created successfully!")
    print(f"  Inserted: {inserted_count} artifacts")
    print(f"  Missing embeddings: {missing_count} artifacts")


def validate_database(db_path: str):
    """
    Validate the created database.

    Args:
        db_path: Path to database
    """
    print(f"\nValidating database: {db_path}")

    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()

    # Count rows
    cursor.execute("SELECT COUNT(*) FROM synthetic_artifacts")
    total_rows = cursor.fetchone()[0]
    print(f"✓ Total rows: {total_rows}")

    # Check sample embedding
    cursor.execute("SELECT id, d1, d2, d3, d4, d5, embedding FROM synthetic_artifacts LIMIT 1")
    row = cursor.fetchone()

    if row:
        artifact_id, d1, d2, d3, d4, d5, embedding_json = row
        embedding = json.loads(embedding_json)
        print(f"✓ Sample artifact {artifact_id}:")
        print(f"  Parameters: [{d1:.3f}, {d2:.3f}, {d3:.3f}, {d4:.3f}, {d5:.3f}]")
        print(f"  Embedding dims: {len(embedding)}")
        print(f"  Embedding range: [{min(embedding):.3f}, {max(embedding):.3f}]")

    conn.close()


def main():
    parser = argparse.ArgumentParser(
        description="Generate embeddings for synthetic artifacts and create database"
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="runs/full_test_v3_fullset_highres/checkpoints/best.pt",
        help="Path to model checkpoint"
    )
    parser.add_argument(
        "--synthetic-dir",
        type=str,
        default="data/synthetic",
        help="Root directory containing train/ and val/ subdirectories"
    )
    parser.add_argument(
        "--params-csv",
        type=str,
        default="data/synthetic/synthetic_params.csv",
        help="Path to synthetic parameters CSV"
    )
    parser.add_argument(
        "--output-db",
        type=str,
        default="data/synthetic/synthetic_embeddings.db",
        help="Path to output SQLite database"
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Batch size for embedding generation"
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Device to use (cuda/cpu)"
    )

    args = parser.parse_args()

    # Validate paths
    checkpoint_path = Path(args.checkpoint)
    synthetic_dir = Path(args.synthetic_dir)
    params_csv_path = Path(args.params_csv)
    output_db_path = Path(args.output_db)

    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    if not synthetic_dir.exists():
        raise FileNotFoundError(f"Synthetic directory not found: {synthetic_dir}")
    if not params_csv_path.exists():
        raise FileNotFoundError(f"Parameters CSV not found: {params_csv_path}")

    # Setup device
    device = torch.device(args.device)
    print("="*80)
    print(f"Device: {device}")
    print("="*80)

    # Load model
    model, config = load_model(str(checkpoint_path), device)
    num_points = config.get('num_points', 2048)

    # Load parameters
    params_df = load_parameters_csv(str(params_csv_path))

    # Generate embeddings
    embeddings_dict = generate_embeddings_batch(
        model=model,
        synthetic_dir=synthetic_dir,
        num_points=num_points,
        batch_size=args.batch_size,
        device=device
    )

    # Create database
    create_database(
        output_db_path=str(output_db_path),
        params_df=params_df,
        embeddings_dict=embeddings_dict
    )

    # Validate
    validate_database(str(output_db_path))

    print("\n" + "="*80)
    print("✓ COMPLETE!")
    print("="*80)
    print(f"Database created: {output_db_path}")
    print(f"Total artifacts: {len(embeddings_dict)}")
    print("\nYou can now use this database to:")
    print("  - Interpret embedding space in terms of parameters")
    print("  - Find nearest synthetic neighbors for empirical artifacts")
    print("  - Analyze parameter recovery from embeddings")
    print("  - Build regression models from embeddings to parameters")
    print("="*80)


if __name__ == "__main__":
    main()
