#!/usr/bin/env python3
"""
Create an animation of STL meshes falling and stacking with realistic physics.

This script creates a 16:9 animation where random STL meshes fall from the top
and pile up (constrained to 2D like between glass sheets) until they fill
roughly half the frame height.

Outputs as animated GIF with transparent background for PowerPoint.

Usage:
    python scripts/create_falling_stls_animation_v3.py \
        --output outputs/visualization/falling_stls.gif \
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
from PIL import Image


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


def get_mesh_2d_silhouette(mesh: trimesh.Trimesh, num_points: int = 32) -> Tuple[np.ndarray, np.ndarray]:
    """
    Get detailed 2D silhouette of mesh (XY plane projection).

    Args:
        mesh: Trimesh object
        num_points: Number of points to sample on silhouette

    Returns:
        (silhouette_points, convex_hull_points) - Both normalized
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
    try:
        hull = ConvexHull(points_2d)
        hull_points = points_2d[hull.vertices]

        # Resample hull to get consistent number of points for detailed shape
        from scipy import interpolate

        # Close the loop
        hull_closed = np.vstack([hull_points, hull_points[0]])

        # Parametric distance along hull
        distances = np.cumsum(np.sqrt(np.sum(np.diff(hull_closed, axis=0)**2, axis=1)))
        distances = np.insert(distances, 0, 0)

        # Interpolate to get uniform sampling
        t = np.linspace(0, distances[-1], num_points)
        fx = interpolate.interp1d(distances, hull_closed[:, 0], kind='linear')
        fy = interpolate.interp1d(distances, hull_closed[:, 1], kind='linear')

        silhouette = np.column_stack([fx(t), fy(t)])

    except Exception as e:
        print(f"  Warning: Hull computation failed, using bounding box: {e}")
        # Fallback: use bounding box
        min_xy = points_2d.min(axis=0)
        max_xy = points_2d.max(axis=0)
        hull_points = np.array([
            min_xy,
            [max_xy[0], min_xy[1]],
            max_xy,
            [min_xy[0], max_xy[1]]
        ])
        silhouette = hull_points

    return silhouette, hull_points


def create_physics_world(width: float = 1920, height: float = 1080):
    """
    Create pymunk physics space with boundaries at screen edges.

    Args:
        width: Screen width in pixels
        height: Screen height in pixels

    Returns:
        pymunk.Space object
    """
    space = pymunk.Space()
    space.gravity = (0, -1200)  # Stronger gravity

    # Create ground at BOTTOM of screen (y=0)
    ground = pymunk.Segment(space.static_body, (0, 0), (width, 0), 5)
    ground.friction = 0.95
    ground.elasticity = 0.15

    # Create side walls
    left_wall = pymunk.Segment(space.static_body, (0, 0), (0, height), 5)
    left_wall.friction = 0.95
    left_wall.elasticity = 0.15

    right_wall = pymunk.Segment(space.static_body, (width, 0), (width, height), 5)
    right_wall.friction = 0.95
    right_wall.elasticity = 0.15

    space.add(ground, left_wall, right_wall)

    return space


def add_falling_mesh(space: pymunk.Space, mesh_path: Path, start_x: float,
                     start_y: float, scale: float = 40.0):
    """
    Add a falling mesh to the physics simulation.

    Args:
        space: pymunk.Space
        mesh_path: Path to STL file
        start_x: Starting X position
        start_y: Starting Y position
        scale: Scale factor for mesh size

    Returns:
        (body, shape, silhouette_normalized, scale)
    """
    # Load mesh
    mesh_data = trimesh.load(mesh_path, force='mesh', process=False)

    # Get 2D silhouette with detail
    silhouette_normalized, hull_normalized = get_mesh_2d_silhouette(mesh_data, num_points=32)

    # Scale for physics (use simpler convex hull for physics)
    hull_scaled = hull_normalized * scale

    # Convert to list of tuples for pymunk
    hull_points_list = [tuple(p) for p in hull_scaled]

    # Calculate mass and moment based on size
    area = np.abs(np.sum(hull_scaled[:-1, 0] * hull_scaled[1:, 1] - hull_scaled[1:, 0] * hull_scaled[:-1, 1])) / 2
    mass = max(1.0, area / 1000.0)  # Mass proportional to area

    try:
        moment = pymunk.moment_for_poly(mass, hull_points_list)
    except:
        moment = mass * 1000  # Fallback

    # Create body
    body = pymunk.Body(mass, moment)
    body.position = start_x, start_y

    # Add some random rotation
    body.angle = random.uniform(0, 2 * np.pi)

    # Random initial velocity
    body.velocity = (random.uniform(-80, 80), random.uniform(-50, 0))
    body.angular_velocity = random.uniform(-3, 3)

    # Create polygon shape
    try:
        shape = pymunk.Poly(body, hull_points_list)
        shape.friction = 0.95
        shape.elasticity = 0.1
    except Exception as e:
        print(f"  Warning: Could not create polygon for {mesh_path.name}: {e}")
        return None

    space.add(body, shape)

    return body, shape, silhouette_normalized, scale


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
        self.dt = 1.0 / (fps * 3)  # Smaller timestep for stability

        # Objects in simulation
        self.objects = []  # List of (body, shape, silhouette_normalized, scale)

        # Spawn parameters
        self.spawn_interval = max(1, int(fps * 0.12))  # Spawn every 0.12 seconds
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

        # Random scale variation
        scale = random.uniform(35.0, 50.0)

        # Add to physics
        result = add_falling_mesh(
            self.space, self.stl_files[self.spawn_index], x, y, scale
        )

        if result is not None:
            body, shape, silhouette, obj_scale = result
            self.objects.append((body, shape, silhouette, obj_scale))

        self.spawn_index += 1

    def update(self, frame):
        """Update animation frame."""
        # Spawn new objects
        if frame >= self.next_spawn_frame and self.spawn_index < self.max_objects:
            self.spawn_object()
            self.next_spawn_frame = frame + self.spawn_interval

        # Step physics multiple times for stability
        for _ in range(3):
            self.space.step(self.dt)

    def render_frame(self, ax, frame):
        """Render current frame."""
        ax.clear()
        ax.set_xlim(0, self.width)
        ax.set_ylim(0, self.height)
        ax.set_aspect('equal')
        ax.axis('off')

        # Render all objects
        for body, shape, silhouette_norm, obj_scale in self.objects:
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
                transformed = (silhouette_norm * obj_scale) @ rotation_matrix.T
                transformed[:, 0] += body.position.x
                transformed[:, 1] += body.position.y

                # Calculate simple shading based on rotation
                # Simulate light from upper left
                shade_factor = 0.5 + 0.5 * np.cos(body.angle + np.pi/4)
                shade_factor = np.clip(shade_factor, 0.4, 1.0)

                color_shaded = tuple(c * shade_factor for c in self.color)

                # Draw polygon with the detailed silhouette
                polygon = MPLPolygon(
                    transformed,
                    facecolor=color_shaded,
                    edgecolor=(0, 0, 0, 0.3),
                    linewidth=0.8,
                    alpha=1.0,
                    zorder=int(body.position.y)
                )
                ax.add_patch(polygon)


def create_animation(stl_files: List[Path], output_path: Path, color: tuple,
                    width: int = 1920, height: int = 1080, fps: int = 30,
                    duration: float = 10.0, seed: int = 42):
    """
    Create the falling STLs animation as GIF.

    Args:
        stl_files: List of STL file paths
        output_path: Output GIF file path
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

    # Create figure with transparent background
    dpi = 100
    fig = plt.figure(figsize=(width/dpi, height/dpi), dpi=dpi, facecolor='none')
    ax = fig.add_subplot(111)
    ax.set_facecolor('none')
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)

    # Render frames and save as images
    frames = []
    print("\n  Rendering frames...")

    for frame in range(anim.total_frames):
        if frame % 10 == 0 or frame == anim.total_frames - 1:
            print(f"    Frame {frame+1}/{anim.total_frames}...")

        anim.update(frame)
        anim.render_frame(ax, frame)

        # Save frame to buffer
        fig.canvas.draw()

        # Get RGBA data
        buf = fig.canvas.buffer_rgba()
        w, h = fig.canvas.get_width_height()
        img = np.frombuffer(buf, dtype=np.uint8).reshape(h, w, 4)

        # Convert to PIL Image
        pil_img = Image.fromarray(img, 'RGBA')
        frames.append(pil_img)

    plt.close()

    # Save as animated GIF
    print(f"\n  Saving animated GIF...")
    frames[0].save(
        output_path,
        save_all=True,
        append_images=frames[1:],
        duration=1000//fps,
        loop=0,
        transparency=0,
        disposal=2
    )

    print(f"✓ Animation saved: {output_path}")
    print(f"  File size: {output_path.stat().st_size / 1024 / 1024:.2f} MB")


def main():
    parser = argparse.ArgumentParser(
        description="Create falling STLs animation with physics as transparent GIF"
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
        default="outputs/visualization/falling_stls.gif",
        help="Output GIF file path"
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
