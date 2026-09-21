#!/usr/bin/env python3
"""
Create visualization grids for conference presentation.

This script creates:
1. A 3x3 grid of mesh renders (STL files)
2. A 3x3 grid of point cloud renders (same artifacts)

Both with transparent background and specified color.

Usage:
    python scripts/create_visualization_grid.py \
        --output-dir outputs/visualization \
        --color "#4daae2" \
        --seed 42
"""

import argparse
import numpy as np
import trimesh
import matplotlib.pyplot as plt
from matplotlib import cm
from pathlib import Path
import random
from mpl_toolkits.mplot3d import Axes3D
from mpl_toolkits.mplot3d.art3d import Poly3DCollection


def hex_to_rgb(hex_color: str) -> tuple:
    """Convert hex color to RGB tuple (0-1 range)."""
    hex_color = hex_color.lstrip('#')
    return tuple(int(hex_color[i:i+2], 16) / 255.0 for i in (0, 2, 4))


def find_random_stl_files(data_dir: Path, n: int = 9, seed: int = 42) -> list:
    """
    Find n random STL files from empirical data.

    Args:
        data_dir: Root data directory
        n: Number of files to select
        seed: Random seed for reproducibility

    Returns:
        List of Path objects
    """
    # Search in empirical directory
    empirical_dir = data_dir / 'empirical'
    all_stls = list(empirical_dir.rglob('*.stl'))

    print(f"Found {len(all_stls)} STL files")

    # Set seed and select random files
    random.seed(seed)
    selected = random.sample(all_stls, min(n, len(all_stls)))

    print(f"Selected {len(selected)} random files:")
    for f in selected:
        print(f"  - {f.relative_to(data_dir)}")

    return selected


def sample_points_from_mesh(mesh: trimesh.Trimesh, num_points: int = 2048) -> np.ndarray:
    """Sample points from mesh surface."""
    if mesh.faces is not None and len(mesh.faces) > 0:
        points, _ = trimesh.sample.sample_surface(mesh, num_points)
        return points.astype(np.float32)

    # Fallback to vertices
    vertices = np.asarray(mesh.vertices, dtype=np.float32)
    if vertices.shape[0] == 0:
        raise ValueError("Mesh has no faces and no vertices.")

    replace = vertices.shape[0] < num_points
    idx = np.random.choice(vertices.shape[0], size=num_points, replace=replace)
    return vertices[idx]


def normalize_mesh(mesh: trimesh.Trimesh):
    """Center and normalize mesh to unit sphere."""
    # Center
    mesh.vertices -= mesh.vertices.mean(axis=0)

    # Normalize to unit sphere
    max_radius = np.linalg.norm(mesh.vertices, axis=1).max()
    if max_radius > 1e-8:
        mesh.vertices /= max_radius


def normalize_points(points: np.ndarray) -> np.ndarray:
    """Center and normalize points to unit sphere."""
    # Center
    points = points - points.mean(axis=0)

    # Normalize to unit sphere
    max_radius = np.linalg.norm(points, axis=1).max()
    if max_radius > 1e-8:
        points = points / max_radius

    return points


def render_mesh_subplot(ax, mesh: trimesh.Trimesh, color: tuple, elev: float = 30, azim: float = 45):
    """
    Render a single mesh in a subplot with realistic shading.

    Args:
        ax: Matplotlib 3D axis
        mesh: Trimesh object
        color: RGB color tuple
        elev: Elevation angle for view
        azim: Azimuth angle for view
    """
    # Ensure mesh has face normals and fix winding
    if not hasattr(mesh, 'face_normals') or mesh.face_normals is None:
        mesh.fix_normals()

    # Make sure normals point outward consistently
    # Check if mesh is watertight and fix normals accordingly
    if mesh.is_watertight:
        mesh.fix_normals()

    # Define light direction: 45 degrees to the left and 20 degrees above
    # Start with view direction, then rotate
    light_azim = azim - 45  # 45 degrees to the left
    light_elev = elev + 20  # 20 degrees above

    # Convert spherical to cartesian for light direction
    light_azim_rad = np.deg2rad(light_azim)
    light_elev_rad = np.deg2rad(light_elev)
    light_direction = np.array([
        np.cos(light_elev_rad) * np.cos(light_azim_rad),
        np.cos(light_elev_rad) * np.sin(light_azim_rad),
        np.sin(light_elev_rad)
    ])
    light_direction = light_direction / np.linalg.norm(light_direction)

    # Calculate lighting intensity for each face (Lambert's cosine law)
    face_normals = mesh.face_normals
    lighting = np.dot(face_normals, light_direction)

    # Use absolute value to handle potentially inverted normals
    # This ensures both sides of faces are lit
    lighting = np.abs(lighting)

    # Clamp lighting to [0, 1] and add ambient light
    ambient = 0.3  # Ambient light intensity
    diffuse = 0.7  # Diffuse light intensity
    lighting = np.clip(lighting, 0, 1)
    lighting = ambient + diffuse * lighting

    # Apply lighting to color
    base_color = np.array(color)
    face_colors = base_color * lighting[:, np.newaxis]
    face_colors = np.clip(face_colors, 0, 1)

    # Create mesh collection with shaded colors
    mesh_collection = Poly3DCollection(
        mesh.vertices[mesh.faces],
        facecolors=face_colors,
        edgecolors='none',
        alpha=1.0,
        linewidths=0
    )

    ax.add_collection3d(mesh_collection)

    # Set limits
    scale = 1.0
    ax.set_xlim([-scale, scale])
    ax.set_ylim([-scale, scale])
    ax.set_zlim([-scale, scale])

    # Set view angle
    ax.view_init(elev=elev, azim=azim)

    # Remove axes
    ax.set_axis_off()
    ax.set_box_aspect([1, 1, 1])


def render_pointcloud_subplot(ax, points: np.ndarray, color: tuple, elev: float = 30, azim: float = 45):
    """
    Render a single point cloud in a subplot.

    Args:
        ax: Matplotlib 3D axis
        points: Nx3 numpy array
        color: RGB color tuple
        elev: Elevation angle for view
        azim: Azimuth angle for view
    """
    ax.scatter(
        points[:, 0],
        points[:, 1],
        points[:, 2],
        c=[color],
        s=1.5,
        alpha=1.0,
        edgecolors='none'
    )

    # Set limits
    scale = 1.0
    ax.set_xlim([-scale, scale])
    ax.set_ylim([-scale, scale])
    ax.set_zlim([-scale, scale])

    # Set view angle
    ax.view_init(elev=elev, azim=azim)

    # Remove axes
    ax.set_axis_off()
    ax.set_box_aspect([1, 1, 1])


def create_mesh_grid(
    stl_files: list,
    output_path: Path,
    color: tuple,
    grid_rows: int = 3,
    grid_cols: int = 3,
    elev: float = 30,
    azim: float = 45,
    dpi: int = 300
):
    """
    Create a grid of mesh renders.

    Args:
        stl_files: List of STL file paths
        output_path: Output PNG path
        color: RGB color tuple
        grid_rows: Number of rows in grid
        grid_cols: Number of columns in grid
        elev: Elevation angle for view
        azim: Azimuth angle for view
        dpi: DPI for output image
    """
    print(f"\nCreating mesh grid ({grid_rows}x{grid_cols})...")

    n_items = grid_rows * grid_cols
    # Create figure with subplots
    fig = plt.figure(figsize=(grid_cols * 4, grid_rows * 4))

    for idx, stl_file in enumerate(stl_files[:n_items]):
        print(f"  Rendering mesh {idx+1}/{n_items}: {stl_file.name}")

        # Load and normalize mesh
        mesh = trimesh.load(stl_file, force='mesh', process=False)
        normalize_mesh(mesh)

        # Create subplot
        ax = fig.add_subplot(grid_rows, grid_cols, idx + 1, projection='3d')
        render_mesh_subplot(ax, mesh, color, elev=elev, azim=azim)

    # Adjust layout
    plt.tight_layout(pad=0.5)

    # Save with transparent background
    print(f"  Saving to: {output_path}")
    plt.savefig(
        output_path,
        dpi=dpi,
        bbox_inches='tight',
        transparent=True,
        facecolor='none',
        edgecolor='none'
    )
    plt.close()

    print(f"✓ Mesh grid saved: {output_path}")


def create_pointcloud_grid(
    stl_files: list,
    output_path: Path,
    color: tuple,
    grid_rows: int = 3,
    grid_cols: int = 3,
    num_points: int = 2048,
    elev: float = 30,
    azim: float = 45,
    dpi: int = 300
):
    """
    Create a grid of point cloud renders.

    Args:
        stl_files: List of STL file paths (same as mesh grid)
        output_path: Output PNG path
        color: RGB color tuple
        grid_rows: Number of rows in grid
        grid_cols: Number of columns in grid
        num_points: Number of points to sample
        elev: Elevation angle for view (same as mesh)
        azim: Azimuth angle for view (same as mesh)
        dpi: DPI for output image
    """
    print(f"\nCreating point cloud grid ({grid_rows}x{grid_cols})...")

    n_items = grid_rows * grid_cols
    # Create figure with subplots
    fig = plt.figure(figsize=(grid_cols * 4, grid_rows * 4))

    for idx, stl_file in enumerate(stl_files[:n_items]):
        print(f"  Rendering point cloud {idx+1}/{n_items}: {stl_file.name}")

        # Load mesh and sample points
        mesh = trimesh.load(stl_file, force='mesh', process=False)
        points = sample_points_from_mesh(mesh, num_points)
        points = normalize_points(points)

        # Create subplot
        ax = fig.add_subplot(grid_rows, grid_cols, idx + 1, projection='3d')
        render_pointcloud_subplot(ax, points, color, elev=elev, azim=azim)

    # Adjust layout
    plt.tight_layout(pad=0.5)

    # Save with transparent background
    print(f"  Saving to: {output_path}")
    plt.savefig(
        output_path,
        dpi=dpi,
        bbox_inches='tight',
        transparent=True,
        facecolor='none',
        edgecolor='none'
    )
    plt.close()

    print(f"✓ Point cloud grid saved: {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Create visualization grids for presentation"
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default="data",
        help="Root data directory"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs/visualization",
        help="Output directory for PNG files"
    )
    parser.add_argument(
        "--color",
        type=str,
        default="#4daae2",
        help="Hex color for meshes/points"
    )
    parser.add_argument(
        "--grid-rows",
        type=int,
        default=3,
        help="Number of rows in grid"
    )
    parser.add_argument(
        "--grid-cols",
        type=int,
        default=3,
        help="Number of columns in grid"
    )
    parser.add_argument(
        "--num-points",
        type=int,
        default=2048,
        help="Number of points to sample for point cloud"
    )
    parser.add_argument(
        "--elev",
        type=float,
        default=30,
        help="Elevation angle for camera view"
    )
    parser.add_argument(
        "--azim",
        type=float,
        default=45,
        help="Azimuth angle for camera view"
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=300,
        help="DPI for output images"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility"
    )

    args = parser.parse_args()

    # Setup paths
    data_dir = Path(args.data_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Convert color
    color_rgb = hex_to_rgb(args.color)
    print(f"Using color: {args.color} -> RGB{color_rgb}")

    # Calculate total items needed
    n_items = args.grid_rows * args.grid_cols

    # Find random STL files
    print("\n" + "="*80)
    stl_files = find_random_stl_files(data_dir, n=n_items, seed=args.seed)

    # Create mesh grid
    print("\n" + "="*80)
    mesh_output = output_dir / f"mesh_grid_{args.grid_rows}x{args.grid_cols}.png"
    create_mesh_grid(
        stl_files=stl_files,
        output_path=mesh_output,
        color=color_rgb,
        grid_rows=args.grid_rows,
        grid_cols=args.grid_cols,
        elev=args.elev,
        azim=args.azim,
        dpi=args.dpi
    )

    # Create point cloud grid
    print("\n" + "="*80)
    pointcloud_output = output_dir / f"pointcloud_grid_{args.grid_rows}x{args.grid_cols}.png"
    create_pointcloud_grid(
        stl_files=stl_files,
        output_path=pointcloud_output,
        color=color_rgb,
        grid_rows=args.grid_rows,
        grid_cols=args.grid_cols,
        num_points=args.num_points,
        elev=args.elev,
        azim=args.azim,
        dpi=args.dpi
    )

    print("\n" + "="*80)
    print("✓ ALL VISUALIZATIONS COMPLETE!")
    print("="*80)
    print(f"Mesh grid: {mesh_output}")
    print(f"Point cloud grid: {pointcloud_output}")
    print(f"\nBoth images:")
    print(f"  - Use same {n_items} artifacts")
    print(f"  - Grid size: {args.grid_rows}x{args.grid_cols}")
    print(f"  - Use same camera orientation (elev={args.elev}, azim={args.azim})")
    print(f"  - Use color: {args.color}")
    print(f"  - Have transparent backgrounds")
    print(f"  - Resolution: {args.dpi} DPI")
    print("="*80)


if __name__ == "__main__":
    main()
