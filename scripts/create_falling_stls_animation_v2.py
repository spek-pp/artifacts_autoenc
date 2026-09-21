#!/usr/bin/env python3
"""
Create an animation of STL meshes falling and stacking with realistic physics.

This script creates a 16:9 animation where random STL meshes fall from the top
and pile up (constrained to 2D like between glass sheets) until they fill
roughly half the frame height.

Optimized version using 2D silhouettes for faster rendering.

Usage:
    python scripts/create_falling_stls_animation_v2.py \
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
from matplotlib.patches import Polygon as MPLPolygon
from pathlib import Path
import random
from typing import List, Tuple
import pymunk
from scipy.spatial import ConvexHull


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


def get_mesh_2d_silhouette(mesh: trimesh.Trimesh, scale: float = 50.0) -> Tuple[np.ndarray, np.ndarray]:
    """
    Get 2D silhouette of mesh (XY plane projection).

    Args:
        mesh: Trimesh object
        scale: Scale factor for physics coordinates

    Returns:
        (hull_points, all_points_2d) - Hull for physics, all points for rendering
    """
    # Center and normalize mesh
    vertices = mesh.vertices.copy()
    vertices -= vertices.mean(axis=0)
    max_radius = np.linalg.norm(vertices, axis=1).max()
    if max_radius > 1e-8:
        vertices /= max_radius

    # Project to XY plane
    points_2d = vertices[:, :2]

    # Get convex hull for physics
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
    hull_points_scaled = hull_points * scale

    return hull_points_scaled, hull_points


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
    space.gravity = (0, -1000)  # Gravity pointing down

    # Create ground (bottom boundary)
    ground = pymunk.Segment(space.static_body, (0, 0), (width, 0), 5)
    ground.friction = 0.9
    ground.elasticity = 0.2

    # Create side walls
    left_wall = pymunk.Segment(space.static_body, (0, 0), (0, height), 5)
    left_wall.friction = 0.9
    left_wall.elasticity = 0.2

    right_wall = pymunk.Segment(space.static_body, (width, 0), (width, height), 5)
    right_wall.friction = 0.9
    right_wall.elasticity = 0.2

    space.add(ground, left_wall, right_wall)

    return space


def add_falling_mesh(space: pymunk.Space, mesh_path: Path, start_x: float,
                     start_y: float):
    """
    Add a falling mesh to the physics simulation.

    Args:
        space: pymunk.Space
        mesh_path: Path to STL file
        start_x: Starting X position
        start_y: Starting Y position

    Returns:
        (body, shape, hull_vertices_normalized)
    """
    # Load mesh
    mesh_data = trimesh.load(mesh_path, force='mesh', process=False)

    # Get 2D projection
    hull_points_scaled, hull_points_normalized = get_mesh_2d_silhouette(mesh_data, scale=50.0)

    # Convert to list of tuples for pymunk
    hull_points_list = [tuple(p) for p in hull_points_scaled]

    # Calculate mass and moment based on size
    mass = 2.0
    moment = pymunk.moment_for_poly(mass, hull_points_list)

    # Create body
    body = pymunk.Body(mass, moment)
    body.position = start_x, start_y

    # Add some random rotation
    body.angle = random.uniform(0, 2 * np.pi)

    # Random initial velocity
    body.velocity = (random.uniform(-50, 50), random.uniform(-100, 0))
    body.angular_velocity = random.uniform(-2, 2)

    # Create polygon shape
    shape = pymunk.Poly(body, hull_points_list)
    shape.friction = 0.9
    shape.elasticity = 0.15

    space.add(body, shape)

    return body, shape, hull_points_normalized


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
        self.dt = 1.0 / (fps * 2)  # Smaller timestep for stability

        # Objects in simulation
        self.objects = []  # List of (body, shape, hull_vertices_normalized)

        # Spawn parameters
        self.spawn_interval = max(1, int(fps * 0.15))  # Spawn every 0.15 seconds
        self.next_spawn_frame = 0
        self.max_objects = len(stl_files)
        self.spawn_index = 0

    def spawn_object(self):
        """Spawn a new falling object."""
        if self.spawn_index >= len(self.stl_files):
            return

        # Random X position
        margin = 150
        x = random.uniform(margin, self.width - margin)
        y = self.height + 100  # Start above screen

        # Add to physics
        body, shape, hull_verts = add_falling_mesh(
            self.space, self.stl_files[self.spawn_index], x, y
        )

        self.objects.append((body, shape, hull_verts))
        self.spawn_index += 1

    def update(self, frame):
        """Update animation frame."""
        # Spawn new objects
        if frame >= self.next_spawn_frame and self.spawn_index < self.max_objects:
            self.spawn_object()
            self.next_spawn_frame = frame + self.spawn_interval

        # Step physics multiple times for stability
        for _ in range(2):
            self.space.step(self.dt)

    def render_frame(self, ax, frame):
        """Render current frame."""
        ax.clear()
        ax.set_xlim(0, self.width)
        ax.set_ylim(0, self.height)
        ax.set_aspect('equal')
        ax.axis('off')
        ax.set_facecolor((0, 0, 0, 0))  # Transparent

        # Render all objects
        for body, shape, hull_verts_norm in self.objects:
            # Only render if on screen or near it
            if -200 < body.position.y < self.height + 200:
                # Transform vertices
                cos_a = np.cos(body.angle)
                sin_a = np.sin(body.angle)
                rotation_matrix = np.array([
                    [cos_a, -sin_a],
                    [sin_a, cos_a]
                ])

                # Scale, rotate, and translate
                transformed = (hull_verts_norm * 50.0) @ rotation_matrix.T
                transformed[:, 0] += body.position.x
                transformed[:, 1] += body.position.y

                # Calculate simple shading based on position and rotation
                # Simulate light from upper left
                shade_factor = 0.5 + 0.5 * np.cos(body.angle + np.pi/4)
                shade_factor = np.clip(shade_factor, 0.3, 1.0)

                color_shaded = tuple(c * shade_factor for c in self.color)

                # Draw polygon
                polygon = MPLPolygon(
                    transformed,
                    facecolor=color_shaded,
                    edgecolor=(0, 0, 0, 0.2),
                    linewidth=0.5,
                    alpha=1.0,
                    zorder=int(body.position.y)
                )
                ax.add_patch(polygon)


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
    dpi = 100
    fig, ax = plt.subplots(1, 1, figsize=(width/dpi, height/dpi), dpi=dpi)
    fig.patch.set_alpha(0)  # Transparent background

    def animate(frame):
        """Animation function."""
        if frame % 10 == 0:
            print(f"  Rendering frame {frame+1}/{anim.total_frames}...")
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
    writer = Writer(
        fps=fps,
        metadata=dict(artist='artifacts_geom'),
        bitrate=8000,
        extra_args=['-pix_fmt', 'yuva420p', '-vcodec', 'libx264']
    )

    anim_obj.save(str(output_path), writer=writer, savefig_kwargs={'transparent': True, 'facecolor': 'none'})
    plt.close()

    print(f"✓ Animation saved: {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Create falling STLs animation with physics (optimized version)"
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
