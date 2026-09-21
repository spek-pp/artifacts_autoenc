#!/usr/bin/env python3
"""
Create an animation of STL meshes falling and stacking with realistic physics.

This script creates a 16:9 animation where random STL meshes fall from the top
and pile up (constrained to 2D like between glass sheets) until they fill
roughly half the frame height.

Usage:
    python scripts/create_falling_stls_animation.py \
        --output outputs/visualization/falling_stls.mp4 \
        --color "#4daae2" \
        --duration 10 \
        --fps 30
"""

import argparse
import numpy as np
import trimesh
import matplotlib.pyplot as plt
from matplotlib import animation
from matplotlib.patches import Polygon
from pathlib import Path
import random
from typing import List, Tuple
import pymunk
import pymunk.matplotlib_util


def hex_to_rgb(hex_color: str) -> tuple:
    """Convert hex color to RGB tuple (0-1 range)."""
    hex_color = hex_color.lstrip('#')
    return tuple(int(hex_color[i:i+2], 16) / 255.0 for i in (0, 2, 4))


def find_random_stl_files(data_dir: Path, n: int = 50, seed: int = 42) -> list:
    """
    Find n random STL files from empirical data.

    Args:
        data_dir: Root data directory
        n: Number of files to select
        seed: Random seed for reproducibility

    Returns:
        List of Path objects
    """
    empirical_dir = data_dir / 'empirical'
    all_stls = list(empirical_dir.rglob('*.stl'))

    random.seed(seed)
    selected = random.sample(all_stls, min(n, len(all_stls)))

    print(f"Selected {len(selected)} random STL files for animation")
    return selected


def get_mesh_2d_projection(mesh: trimesh.Trimesh, scale: float = 50.0) -> np.ndarray:
    """
    Get 2D projection of mesh (XY plane) and scale for physics simulation.

    Args:
        mesh: Trimesh object
        scale: Scale factor for physics coordinates

    Returns:
        Nx2 array of 2D points forming convex hull
    """
    # Center and normalize mesh
    vertices = mesh.vertices.copy()
    vertices -= vertices.mean(axis=0)
    max_radius = np.linalg.norm(vertices, axis=1).max()
    if max_radius > 1e-8:
        vertices /= max_radius

    # Project to XY plane
    points_2d = vertices[:, :2]

    # Get convex hull
    from scipy.spatial import ConvexHull
    try:
        hull = ConvexHull(points_2d)
        hull_points = points_2d[hull.vertices]
    except:
        # Fallback: use bounding box
        min_xy = points_2d.min(axis=0)
        max_xy = points_2d.max(axis=0)
        hull_points = np.array([
            min_xy,
            [max_xy[0], min_xy[1]],
            max_xy,
            [min_xy[0], max_xy[1]]
        ])

    # Scale for physics
    hull_points *= scale

    return hull_points


def create_physics_world(width: float = 1920, height: float = 1080):
    """
    Create pymunk physics space with boundaries.

    Args:
        width: Screen width in pixels
        height: Screen height in pixels

    Returns:
        pymunk.Space object
    """
    space = pymunk.Space()
    space.gravity = (0, -500)  # Gravity pointing down

    # Create ground (bottom boundary)
    ground = pymunk.Segment(space.static_body, (0, 0), (width, 0), 5)
    ground.friction = 0.7
    ground.elasticity = 0.3

    # Create side walls
    left_wall = pymunk.Segment(space.static_body, (0, 0), (0, height), 5)
    left_wall.friction = 0.7
    left_wall.elasticity = 0.3

    right_wall = pymunk.Segment(space.static_body, (width, 0), (width, height), 5)
    right_wall.friction = 0.7
    right_wall.elasticity = 0.3

    space.add(ground, left_wall, right_wall)

    return space


def add_falling_mesh(space: pymunk.Space, mesh_path: Path, start_x: float,
                     start_y: float, mesh_data: trimesh.Trimesh = None):
    """
    Add a falling mesh to the physics simulation.

    Args:
        space: pymunk.Space
        mesh_path: Path to STL file
        start_x: Starting X position
        start_y: Starting Y position
        mesh_data: Pre-loaded mesh data (optional)

    Returns:
        (body, shape, mesh_data, hull_points_local)
    """
    if mesh_data is None:
        mesh_data = trimesh.load(mesh_path, force='mesh', process=False)

    # Get 2D projection
    hull_points = get_mesh_2d_projection(mesh_data, scale=50.0)

    # Convert to list of tuples for pymunk
    hull_points_list = [tuple(p) for p in hull_points]

    # Calculate mass and moment based on size
    mass = 1.0
    moment = pymunk.moment_for_poly(mass, hull_points_list)

    # Create body
    body = pymunk.Body(mass, moment)
    body.position = start_x, start_y

    # Add some random rotation
    body.angle = random.uniform(0, 2 * np.pi)

    # Create polygon shape
    shape = pymunk.Poly(body, hull_points_list)
    shape.friction = 0.8
    shape.elasticity = 0.2

    space.add(body, shape)

    return body, shape, mesh_data, hull_points


def compute_mesh_lighting(mesh: trimesh.Trimesh, light_direction: np.ndarray) -> np.ndarray:
    """
    Compute per-face lighting for mesh.

    Args:
        mesh: Trimesh object
        light_direction: 3D light direction vector

    Returns:
        Array of lighting intensities per face
    """
    if not hasattr(mesh, 'face_normals') or mesh.face_normals is None:
        mesh.fix_normals()

    if mesh.is_watertight:
        mesh.fix_normals()

    lighting = np.dot(mesh.face_normals, light_direction)
    lighting = np.abs(lighting)

    # Add ambient + diffuse
    ambient = 0.3
    diffuse = 0.7
    lighting = np.clip(lighting, 0, 1)
    lighting = ambient + diffuse * lighting

    return lighting


def render_mesh_at_position(ax, mesh: trimesh.Trimesh, x: float, y: float,
                            angle: float, color: tuple, light_direction: np.ndarray,
                            scale: float = 50.0, elev: float = 30, azim: float = 45):
    """
    Render a 3D mesh at a specific 2D position.

    This is tricky: we need to show 3D mesh but position it based on 2D physics.
    We'll project the mesh to 2D and translate it.

    Args:
        ax: Matplotlib axis
        mesh: Trimesh object
        x, y: Position in screen coordinates
        angle: Rotation angle (radians)
        color: RGB color tuple
        light_direction: Light direction for shading
        scale: Scale factor
        elev: Elevation for 3D view
        azim: Azimuth for 3D view
    """
    # Compute lighting
    lighting = compute_mesh_lighting(mesh, light_direction)

    # Apply lighting to color
    base_color = np.array(color)
    face_colors = base_color * lighting[:, np.newaxis]
    face_colors = np.clip(face_colors, 0, 1)

    # Get 2D projection of mesh
    vertices = mesh.vertices.copy()
    vertices -= vertices.mean(axis=0)
    max_radius = np.linalg.norm(vertices, axis=1).max()
    if max_radius > 1e-8:
        vertices /= max_radius

    # Apply rotation around Z axis
    cos_a = np.cos(angle)
    sin_a = np.sin(angle)
    rotation_matrix = np.array([
        [cos_a, -sin_a, 0],
        [sin_a, cos_a, 0],
        [0, 0, 1]
    ])
    vertices = vertices @ rotation_matrix.T

    # Scale and translate
    vertices *= scale
    vertices[:, 0] += x
    vertices[:, 1] += y

    # Project to 2D (just take XY)
    vertices_2d = vertices[:, :2]

    # Draw each face as a polygon
    for i, face in enumerate(mesh.faces):
        face_verts = vertices_2d[face]
        polygon = Polygon(face_verts, facecolor=face_colors[i],
                         edgecolor='none', alpha=1.0, zorder=y)
        ax.add_patch(polygon)


class FallingSTLAnimation:
    """Animation of falling STL meshes with physics."""

    def __init__(self, stl_files: List[Path], width: int = 1920, height: int = 1080,
                 color: tuple = (0.3, 0.67, 0.89), fps: int = 30,
                 duration: float = 10.0, seed: int = 42):
        self.stl_files = stl_files
        self.width = width
        self.height = height
        self.color = color
        self.fps = fps
        self.duration = duration
        self.total_frames = int(duration * fps)

        random.seed(seed)
        np.random.seed(seed)

        # Physics
        self.space = create_physics_world(width, height)
        self.dt = 1.0 / fps

        # Objects in simulation
        self.objects = []  # List of (body, shape, mesh_data, hull_points)

        # Light direction (from upper left)
        self.light_direction = np.array([-0.5, -0.2, 0.8])
        self.light_direction /= np.linalg.norm(self.light_direction)

        # Spawn parameters
        self.spawn_interval = max(1, int(fps * 0.2))  # Spawn every 0.2 seconds
        self.next_spawn_frame = 0
        self.max_objects = len(stl_files)
        self.spawn_index = 0

        # Target fill height
        self.target_fill_height = height * 0.5

    def spawn_object(self):
        """Spawn a new falling object."""
        if self.spawn_index >= len(self.stl_files):
            return

        # Random X position
        margin = 100
        x = random.uniform(margin, self.width - margin)
        y = self.height + 100  # Start above screen

        # Load mesh
        mesh_path = self.stl_files[self.spawn_index]
        mesh_data = trimesh.load(mesh_path, force='mesh', process=False)

        # Add to physics
        body, shape, mesh_data, hull_points = add_falling_mesh(
            self.space, mesh_path, x, y, mesh_data
        )

        self.objects.append((body, shape, mesh_data, hull_points))
        self.spawn_index += 1

    def update(self, frame):
        """Update animation frame."""
        # Spawn new objects
        if frame >= self.next_spawn_frame and self.spawn_index < self.max_objects:
            self.spawn_object()
            self.next_spawn_frame = frame + self.spawn_interval

        # Step physics
        self.space.step(self.dt)

    def get_current_max_height(self):
        """Get the current maximum height of stacked objects."""
        if not self.objects:
            return 0
        return max(body.position.y for body, _, _, _ in self.objects)

    def render_frame(self, ax, frame):
        """Render current frame."""
        ax.clear()
        ax.set_xlim(0, self.width)
        ax.set_ylim(0, self.height)
        ax.set_aspect('equal')
        ax.axis('off')

        # Render all objects
        for body, shape, mesh_data, hull_points in self.objects:
            # Only render if on screen
            if body.position.y < self.height + 200:
                render_mesh_at_position(
                    ax, mesh_data,
                    body.position.x, body.position.y,
                    body.angle,
                    self.color,
                    self.light_direction,
                    scale=50.0
                )


def create_animation(stl_files: List[Path], output_path: Path, color: tuple,
                    width: int = 1920, height: int = 1080, fps: int = 30,
                    duration: float = 10.0, seed: int = 42):
    """
    Create the falling STLs animation.

    Args:
        stl_files: List of STL file paths
        output_path: Output video file path
        color: RGB color tuple
        width: Video width
        height: Video height
        fps: Frames per second
        duration: Duration in seconds
        seed: Random seed
    """
    print(f"\nCreating falling STLs animation...")
    print(f"  Resolution: {width}x{height}")
    print(f"  Duration: {duration}s @ {fps} fps")
    print(f"  Total frames: {int(duration * fps)}")
    print(f"  Output: {output_path}")

    # Create animation object
    anim = FallingSTLAnimation(
        stl_files, width, height, color, fps, duration, seed
    )

    # Create figure
    fig, ax = plt.subplots(1, 1, figsize=(width/100, height/100), dpi=100)
    fig.patch.set_alpha(0)  # Transparent background

    def animate(frame):
        """Animation function."""
        print(f"  Rendering frame {frame+1}/{anim.total_frames}...", end='\r')
        anim.update(frame)
        anim.render_frame(ax, frame)
        return ax,

    # Create animation
    anim_obj = animation.FuncAnimation(
        fig, animate, frames=anim.total_frames,
        interval=1000/fps, blit=False
    )

    # Save as video
    print(f"\n  Saving video...")
    Writer = animation.writers['ffmpeg']
    writer = Writer(fps=fps, metadata=dict(artist='artifacts_geom'),
                   bitrate=5000, extra_args=['-pix_fmt', 'yuva420p'])

    anim_obj.save(str(output_path), writer=writer, savefig_kwargs={'transparent': True})
    plt.close()

    print(f"✓ Animation saved: {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Create falling STLs animation with physics"
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default="data",
        help="Root data directory"
    )
    parser.add_argument(
        "--output",
        type=str,
        default="outputs/visualization/falling_stls.mp4",
        help="Output video file path"
    )
    parser.add_argument(
        "--color",
        type=str,
        default="#4daae2",
        help="Hex color for meshes"
    )
    parser.add_argument(
        "--width",
        type=int,
        default=1920,
        help="Video width in pixels"
    )
    parser.add_argument(
        "--height",
        type=int,
        default=1080,
        help="Video height in pixels"
    )
    parser.add_argument(
        "--fps",
        type=int,
        default=30,
        help="Frames per second"
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=10.0,
        help="Duration in seconds"
    )
    parser.add_argument(
        "--num-objects",
        type=int,
        default=50,
        help="Number of falling objects"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed"
    )

    args = parser.parse_args()

    # Setup paths
    data_dir = Path(args.data_dir)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Convert color
    color_rgb = hex_to_rgb(args.color)
    print(f"Using color: {args.color} -> RGB{color_rgb}")

    # Find random STL files
    print("\n" + "="*80)
    stl_files = find_random_stl_files(data_dir, n=args.num_objects, seed=args.seed)

    # Create animation
    print("="*80)
    create_animation(
        stl_files=stl_files,
        output_path=output_path,
        color=color_rgb,
        width=args.width,
        height=args.height,
        fps=args.fps,
        duration=args.duration,
        seed=args.seed
    )

    print("="*80)
    print("✓ ANIMATION COMPLETE!")
    print("="*80)


if __name__ == "__main__":
    main()
