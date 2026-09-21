#!/usr/bin/env python3
"""
Add VAE embeddings to the GAUK artifacts database.

This script reads embeddings from a CSV file and adds them as a JSON column
to each task table (aes_task, eng_task, avg_task) in the SQLite database.

Usage:
    python scripts/add_embeddings_to_db.py \
        --db-path data/chain_data/GAUK_artifacts_ALL.db \
        --embeddings-csv runs/full_test_v3_fullset_highres/eval_empirical_inspect/empirical/embeddings.csv \
        --dry-run  # Optional: preview changes without modifying database
"""

import argparse
import sqlite3
import json
import pandas as pd
from pathlib import Path
from typing import Dict, List, Tuple


def extract_artifact_info(artifact_path: str) -> Tuple[str, str]:
    """
    Extract task type and artifact code from artifact path.

    Args:
        artifact_path: Path like "aes_task/AB3.stl"

    Returns:
        Tuple of (task_type, artifact_code)
        Example: ("aes_task", "AB3")
    """
    parts = artifact_path.split('/')
    task_type = parts[0]
    artifact_code = parts[-1].replace('.stl', '')
    return task_type, artifact_code


def load_embeddings(embeddings_csv_path: str) -> Dict[str, Dict[str, List[float]]]:
    """
    Load embeddings from CSV and organize by task type and artifact code.

    Args:
        embeddings_csv_path: Path to embeddings CSV file

    Returns:
        Nested dict: {task_type: {artifact_code: [z0, z1, ..., z127]}}
    """
    print(f"Loading embeddings from: {embeddings_csv_path}")
    df = pd.read_csv(embeddings_csv_path)

    # Get embedding columns (z0, z1, ..., z127)
    embedding_cols = [col for col in df.columns if col.startswith('z')]
    n_dims = len(embedding_cols)
    print(f"Found {n_dims} embedding dimensions")

    # Organize embeddings by task and artifact code
    embeddings_by_task = {}

    for _, row in df.iterrows():
        task_type, artifact_code = extract_artifact_info(row['artifact_path'])

        # Extract embedding as list
        embedding = [float(row[col]) for col in embedding_cols]

        if task_type not in embeddings_by_task:
            embeddings_by_task[task_type] = {}

        embeddings_by_task[task_type][artifact_code] = embedding

    # Print summary
    for task_type, artifacts in embeddings_by_task.items():
        print(f"  {task_type}: {len(artifacts)} artifacts")

    return embeddings_by_task


def add_embedding_column(conn: sqlite3.Connection, table_name: str, dry_run: bool = False):
    """
    Add 'embedding' column to table if it doesn't exist.

    Args:
        conn: SQLite database connection
        table_name: Name of table to modify
        dry_run: If True, don't actually modify database
    """
    cursor = conn.cursor()

    # Check if column already exists
    cursor.execute(f"PRAGMA table_info({table_name});")
    columns = [col[1] for col in cursor.fetchall()]

    if 'embedding' in columns:
        print(f"  Column 'embedding' already exists in {table_name}")
        return

    if dry_run:
        print(f"  [DRY RUN] Would add 'embedding' column to {table_name}")
    else:
        print(f"  Adding 'embedding' column to {table_name}")
        cursor.execute(f"ALTER TABLE {table_name} ADD COLUMN embedding TEXT;")
        conn.commit()


def update_embeddings(
    conn: sqlite3.Connection,
    table_name: str,
    embeddings: Dict[str, List[float]],
    dry_run: bool = False
) -> Tuple[int, int, List[str]]:
    """
    Update embeddings for all artifacts in a table.

    Args:
        conn: SQLite database connection
        table_name: Name of table to update
        embeddings: Dict mapping artifact_code to embedding vector
        dry_run: If True, don't actually modify database

    Returns:
        Tuple of (updated_count, missing_count, missing_ids)
    """
    cursor = conn.cursor()

    # Get all artifact IDs from table
    cursor.execute(f"SELECT id FROM {table_name};")
    db_ids = [row[0] for row in cursor.fetchall()]

    updated_count = 0
    missing_ids = []

    for artifact_id in db_ids:
        if artifact_id in embeddings:
            embedding_vector = embeddings[artifact_id]
            embedding_json = json.dumps(embedding_vector)

            if dry_run:
                print(f"    [DRY RUN] Would update {artifact_id}: {len(embedding_vector)} dims")
            else:
                cursor.execute(
                    f"UPDATE {table_name} SET embedding = ? WHERE id = ?;",
                    (embedding_json, artifact_id)
                )
            updated_count += 1
        else:
            missing_ids.append(artifact_id)

    if not dry_run:
        conn.commit()

    return updated_count, len(missing_ids), missing_ids


def main():
    parser = argparse.ArgumentParser(
        description="Add VAE embeddings to GAUK artifacts database"
    )
    parser.add_argument(
        "--db-path",
        type=str,
        default="data/chain_data/GAUK_artifacts_ALL.db",
        help="Path to SQLite database"
    )
    parser.add_argument(
        "--embeddings-csv",
        type=str,
        default="runs/full_test_v3_fullset_highres/eval_empirical_inspect/empirical/embeddings.csv",
        help="Path to embeddings CSV file"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview changes without modifying database"
    )

    args = parser.parse_args()

    # Validate paths
    db_path = Path(args.db_path)
    embeddings_csv_path = Path(args.embeddings_csv)

    if not db_path.exists():
        raise FileNotFoundError(f"Database not found: {db_path}")
    if not embeddings_csv_path.exists():
        raise FileNotFoundError(f"Embeddings CSV not found: {embeddings_csv_path}")

    # Load embeddings
    print("\n" + "="*80)
    embeddings_by_task = load_embeddings(str(embeddings_csv_path))

    # Map task types to table names
    task_to_table = {
        'aes_task': 'aes_task',
        'eng_task': 'eng_task',
        'avg_task': 'avg_task'
    }

    # Connect to database
    print("\n" + "="*80)
    print(f"Connecting to database: {db_path}")
    if args.dry_run:
        print("[DRY RUN MODE] No changes will be made to the database")
    conn = sqlite3.connect(str(db_path))

    # Process each table
    total_updated = 0
    total_missing = 0
    all_missing_ids = []

    for task_type, table_name in task_to_table.items():
        print("\n" + "="*80)
        print(f"Processing: {table_name}")
        print("-"*80)

        if task_type not in embeddings_by_task:
            print(f"  WARNING: No embeddings found for {task_type}")
            continue

        # Add column if needed
        add_embedding_column(conn, table_name, dry_run=args.dry_run)

        # Update embeddings
        embeddings = embeddings_by_task[task_type]
        updated, missing, missing_ids = update_embeddings(
            conn, table_name, embeddings, dry_run=args.dry_run
        )

        print(f"  Updated: {updated} artifacts")
        if missing > 0:
            print(f"  WARNING: {missing} artifacts missing embeddings:")
            for artifact_id in missing_ids[:10]:  # Show first 10
                print(f"    - {artifact_id}")
            if len(missing_ids) > 10:
                print(f"    ... and {len(missing_ids) - 10} more")

        total_updated += updated
        total_missing += missing
        all_missing_ids.extend(missing_ids)

    # Print summary
    print("\n" + "="*80)
    print("SUMMARY")
    print("="*80)
    print(f"Total artifacts updated: {total_updated}")
    print(f"Total artifacts missing embeddings: {total_missing}")

    if args.dry_run:
        print("\n[DRY RUN COMPLETE] No changes were made to the database.")
        print("Run without --dry-run to apply changes.")
    else:
        print(f"\nDatabase updated successfully: {db_path}")
        print(f"Backup available at: {db_path}.backup")

    conn.close()

    if total_missing > 0:
        print("\nWARNING: Some artifacts are missing embeddings.")
        print("This may indicate a mismatch between database IDs and embedding file paths.")

    print("="*80)


if __name__ == "__main__":
    main()
