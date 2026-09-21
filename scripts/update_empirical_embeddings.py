#!/usr/bin/env python3
"""
Regenerate empirical embeddings and update the database.

This script:
1. Loads the same VAE model used for synthetic embeddings
2. Generates fresh embeddings for all empirical STL files
3. Updates the GAUK_artifacts_ALL.db database with new embeddings
4. Ensures compatibility with synthetic embeddings

Usage:
    python scripts/update_empirical_embeddings.py \
        --checkpoint runs/full_test_v3_fullset_highres/checkpoints/best.pt \
        --empirical-dir data/empirical \
        --db-path data/chain_data/GAUK_artifacts_ALL.db \
        --batch-size 32
"""

import argparse
import sqlite3
import json
import torch
import numpy as np
from pathlib import Path
from tqdm import tqdm
from typing import Dict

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


def extract_task_and_id(stl_path: Path) -> tuple[str, str]:
    """
    Extract task type and artifact ID from STL path.

    Args:
        stl_path: Path like "data/empirical/aes_task/AB3.stl"

    Returns:
        Tuple of (task_type, artifact_id)
        Example: ("aes_task", "AB3")
    """
    # Get parent directory name (task type)
    task_type = stl_path.parent.name
    # Get filename without extension (artifact ID)
    artifact_id = stl_path.stem
    return task_type, artifact_id


def generate_empirical_embeddings(
    model: PointNetFoldingVAE,
    empirical_dir: Path,
    num_points: int,
    batch_size: int,
    device: torch.device,
    center: bool = True,
    unit_sphere_norm: bool = True
) -> Dict[tuple, np.ndarray]:
    """
    Generate embeddings for all empirical STL files.

    Args:
        model: Trained VAE model
        empirical_dir: Root directory containing task subdirectories
        num_points: Number of points to sample from each mesh
        batch_size: Batch size for processing
        device: Device to run on
        center: Whether to center point clouds
        unit_sphere_norm: Whether to normalize to unit sphere

    Returns:
        Dict mapping (task_type, artifact_id) to embedding vector
    """
    print(f"\nGenerating embeddings for empirical artifacts...")
    print(f"Batch size: {batch_size}, Device: {device}")

    embeddings_dict = {}

    # Process each task type
    for task_dir in ['aes_task', 'eng_task', 'avg_task']:
        task_path = empirical_dir / task_dir
        if not task_path.exists():
            print(f"Skipping {task_dir} (not found)")
            continue

        print(f"\nProcessing {task_dir}...")

        # Create dataset
        dataset = STLPointCloudDataset(
            root_dir=str(task_path),
            num_points=num_points,
            center=center,
            unit_sphere_norm=unit_sphere_norm,
            jitter_std=0.0,  # No jitter for embedding extraction
            cache_dir=None,
            recursive=False  # Don't search subdirectories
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
            for batch_data in tqdm(dataloader, desc=f"  {task_dir}"):
                points = batch_data['points'].to(device)
                file_paths = batch_data['path']

                # Get embeddings (mu of posterior)
                mu, logvar = model.encode(points)

                # Convert to numpy and store
                mu_np = mu.cpu().numpy()

                for i, file_path in enumerate(file_paths):
                    task_type, artifact_id = extract_task_and_id(Path(file_path))
                    embeddings_dict[(task_type, artifact_id)] = mu_np[i]

    print(f"\nGenerated {len(embeddings_dict)} total embeddings")
    return embeddings_dict


def update_database_embeddings(
    db_path: str,
    embeddings_dict: Dict[tuple, np.ndarray],
    backup: bool = True
):
    """
    Update embeddings in the database.

    Args:
        db_path: Path to SQLite database
        embeddings_dict: Dict mapping (task_type, artifact_id) to embedding
        backup: Whether to create backup before updating
    """
    db_path = Path(db_path)

    # Create backup
    if backup:
        backup_path = db_path.with_suffix('.db.backup_old')
        print(f"\nCreating backup: {backup_path}")
        import shutil
        shutil.copy2(db_path, backup_path)

    print(f"\nUpdating database: {db_path}")

    # Map task types to table names
    task_to_table = {
        'aes_task': 'aes_task',
        'eng_task': 'eng_task',
        'avg_task': 'avg_task'
    }

    conn = sqlite3.connect(str(db_path))
    cursor = conn.cursor()

    total_updated = 0
    total_missing = 0

    for task_type, table_name in task_to_table.items():
        print(f"\nUpdating {table_name}...")

        # Get all artifact IDs from table
        cursor.execute(f"SELECT id FROM {table_name}")
        db_ids = [row[0] for row in cursor.fetchall()]

        updated = 0
        missing = 0

        for artifact_id in tqdm(db_ids, desc=f"  {table_name}"):
            key = (task_type, artifact_id)

            if key in embeddings_dict:
                embedding = embeddings_dict[key]
                embedding_json = json.dumps(embedding.tolist())

                cursor.execute(
                    f"UPDATE {table_name} SET embedding = ? WHERE id = ?",
                    (embedding_json, artifact_id)
                )
                updated += 1
            else:
                missing += 1
                print(f"    WARNING: No embedding for {artifact_id}")

        conn.commit()
        print(f"  Updated: {updated}, Missing: {missing}")
        total_updated += updated
        total_missing += missing

    conn.close()

    print(f"\n{'='*80}")
    print(f"SUMMARY")
    print(f"{'='*80}")
    print(f"Total artifacts updated: {total_updated}")
    print(f"Total artifacts missing: {total_missing}")
    print(f"Database updated: {db_path}")


def validate_embeddings(db_path: str):
    """
    Validate the updated embeddings in database.

    Args:
        db_path: Path to database
    """
    print(f"\n{'='*80}")
    print("VALIDATION")
    print(f"{'='*80}")

    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()

    for table in ['aes_task', 'eng_task', 'avg_task']:
        cursor.execute(f"SELECT COUNT(*) FROM {table} WHERE embedding IS NOT NULL")
        count_with = cursor.fetchone()[0]

        cursor.execute(f"SELECT COUNT(*) FROM {table}")
        count_total = cursor.fetchone()[0]

        print(f"{table}: {count_with}/{count_total} have embeddings")

        # Check sample
        cursor.execute(f"SELECT id, embedding FROM {table} WHERE embedding IS NOT NULL LIMIT 1")
        row = cursor.fetchone()
        if row:
            artifact_id, emb_json = row
            emb = json.loads(emb_json)
            print(f"  Sample {artifact_id}: {len(emb)} dimensions, range [{min(emb):.3f}, {max(emb):.3f}]")

    conn.close()
    print(f"{'='*80}")


def main():
    parser = argparse.ArgumentParser(
        description="Regenerate empirical embeddings and update database"
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="runs/full_test_v3_fullset_highres/checkpoints/best.pt",
        help="Path to model checkpoint (use same as synthetic embeddings)"
    )
    parser.add_argument(
        "--empirical-dir",
        type=str,
        default="data/empirical",
        help="Root directory containing aes_task/, eng_task/, avg_task/"
    )
    parser.add_argument(
        "--db-path",
        type=str,
        default="data/chain_data/GAUK_artifacts_ALL.db",
        help="Path to GAUK artifacts database"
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
    parser.add_argument(
        "--no-backup",
        action="store_true",
        help="Don't create backup of database before updating"
    )

    args = parser.parse_args()

    # Validate paths
    checkpoint_path = Path(args.checkpoint)
    empirical_dir = Path(args.empirical_dir)
    db_path = Path(args.db_path)

    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    if not empirical_dir.exists():
        raise FileNotFoundError(f"Empirical directory not found: {empirical_dir}")
    if not db_path.exists():
        raise FileNotFoundError(f"Database not found: {db_path}")

    # Setup device
    device = torch.device(args.device)
    print("="*80)
    print(f"Device: {device}")
    print(f"Checkpoint: {checkpoint_path}")
    print("="*80)

    # Load model
    model, config = load_model(str(checkpoint_path), device)
    num_points = config.get('num_points', 2048)

    # Generate embeddings
    embeddings_dict = generate_empirical_embeddings(
        model=model,
        empirical_dir=empirical_dir,
        num_points=num_points,
        batch_size=args.batch_size,
        device=device
    )

    # Update database
    update_database_embeddings(
        db_path=str(db_path),
        embeddings_dict=embeddings_dict,
        backup=not args.no_backup
    )

    # Validate
    validate_embeddings(str(db_path))

    print("\n" + "="*80)
    print("✓ COMPLETE!")
    print("="*80)
    print("Empirical embeddings regenerated and database updated.")
    print("These embeddings are now compatible with synthetic embeddings.")
    print("="*80)


if __name__ == "__main__":
    main()
