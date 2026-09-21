#!/usr/bin/env python3
"""
Create an animation of actual 3D STL meshes falling and stacking with realistic physics.

This script creates a 16:9 animation where random STL meshes (rendered in 3D)
fall from the top and pile up using 2D physics simulation.

Outputs as animated GIF with transparent background for PowerPoint.

Usage:
    python scripts/create_falling_stls_animation_v4.py \
        --output outputs/visualization/falling_stls.gif \
        --color "#4daae2" \
        --duration 8 \
        --fps 24
"""

import argparse
import numpy as np
import trimesh
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from pathlib import Path
import random
from typing import List, Tuple
import pymunk
from scipy.spatial import ConvexHull
from PIL import Image
import io


def hex_to_rgb(hex_color: str) -> tuple:
    """Convert hex color to RGB tuple (0-1 range)."""
    hex_color = hex_color.lstrip('#')
    return tuple(int(hex_color[i:i+2], 16) / 255.0 for i in (0, 2, 4))


def find_random_stl_files(data_dir: Path, n: int = 50, seed: int = 42) -> list:
    """Find n random STL files from empirical data."""
    empirical_dir = data_dir / 'empirical'
    all_stls = list(empirical_dir.rglob('*.stl'))

    random.seed(seed)
    selected = random.sample(all_stls, min(n, len(all_stls)))

    print(f"Selected {len(selected)} random STL files for animation")
    return selected


def normalize_mesh(mesh: trimesh.Trimesh):
    """Center and normalize mesh to unit sphere."""
    mesh.vertices -= mesh.vertices.mean(axis=0)
    max_radius = np.linalg.norm(mesh.vertices, axis=1).max()
    if max_radius > 1e-8:
        mesh.vertices /= max_radius


def compute_mesh_lighting(mesh: trimesh.Trimesh, light_direction: np.ndarray) -> np.ndarray:
    """Compute per-face lighting for mesh."""
    if not hasattr(mesh, 'face_normals') or mesh.face_normals is None:
        mesh.fix_normals()

    if mesh.is_watertight:
        mesh.fix_normals()

    lighting = np.dot(mesh.face_normals, light_direction)
    lighting = np.abs(lighting)

    ambient = 0.3
    diffuse = 0.7
    lighting = np.clip(lighting, 0, 1)
    lighting = ambient + diffuse * lighting

    return lighting


def get_mesh_2d_hull(mesh: trimesh.Trimesh) -> np.ndarray:
    """Get 2D convex hull of mesh for physics."""
    vertices = mesh.vertices.copy()
    points_2d = vertices[:, :2]

    try:
        hull = ConvexHull(points_2d)
        hull_points = points_2d[hull.vertices]
    except:
        min_xy = points_2d.min(axis=0)
        max_xy = points_2d.max(axis=0)
        hull_points = np.array([
            min_xy,
            [max_xy[0], min_xy[1]],
            max_xy,
            [min_xy[0], max_xy[1]]
        ])

    return hull_points


def create_physics_world(width: float = 1920, height: float = 1080):
    """Create pymunk physics space with boundaries."""
    space = pymunk.Space()
    space.gravity = (0, -1500)

    # Ground at bottom
    ground = pymunk.Segment(space.static_body, (0, 0), (width, 0), 5)
    ground.friction = 0.95
    ground.elasticity = 0.1

    # Side walls
    left_wall = pymunk.Segment(space.static_body, (0, 0), (0, height), 5)
    left_wall.friction = 0.95
    left_wall.elasticity = 0.1

    right_wall = pymunk.Segment(space.static_body, (width, 0), (width, height), 5)
    right_wall.friction = 0.95
    right_wall.elasticity = 0.1

    space.add(ground, left_wall, right_wall)

    return space


def add_falling_mesh(space: pymunk.Space, mesh: trimesh.Trimesh, start_x: float,
                     start_y: float, scale: float = 50.0):
    """Add a falling mesh to physics simulation."""

    # Get 2D hull for physics
    hull_normalized = get_mesh_2d_hull(mesh)
    hull_scaled = hull_normalized * scale

    # Convert to list of tuples
    hull_points_list = [tuple(p) for p in hull_scaled]

    # Calculate mass
    area = np.abs(np.sum(hull_scaled[:-1, 0] * hull_scaled[1:, 1] -
                        hull_scaled[1:, 0] * hull_scaled[:-1, 1])) / 2
    mass = max(2.0, area / 800.0)

    try:
        moment = pymunk.moment_for_poly(mass, hull_points_list)
    except:
        moment = mass * 1000

    # Create body
    body = pymunk.Body(mass, moment)
    body.position = start_x, start_y
    body.angle = random.uniform(0, 2 * np.pi)
    body.velocity = (random.uniform(-100, 100), random.uniform(-50, 0))
    body.angular_velocity = random.uniform(-4, 4)

    # Create shape
    try:
        shape = pymunk.Poly(body, hull_points_list)
        shape.friction = 0.95
        shape.elasticity = 0.08
    except:
        return None

    space.add(body, shape)

    return body, shape, scale


class FallingSTLAnimation:
    """Animation of falling 3D STL meshes with 2D physics."""

    def __init__(self, stl_files: List[Path], width: int = 1920, height: int = 1080,
                 color: tuple = (0.3, 0.67, 0.89), fps: int = 24,
                 duration: float = 8.0, seed: int = 42):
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
        self.dt = 1.0 / (fps * 4)

        # Light direction
        light_azim = 0  # degrees (from front)
        light_elev = 50  # degrees above
        light_azim_rad = np.deg2rad(light_azim)
        light_elev_rad = np.deg2rad(light_elev)
        self.light_direction = np.array([
            np.cos(light_elev_rad) * np.cos(light_azim_rad),
            np.cos(light_elev_rad) * np.sin(light_azim_rad),
            np.sin(light_elev_rad)
        ])
        self.light_direction /= np.linalg.norm(self.light_direction)

        # Objects: (body, shape, mesh, scale)
        self.objects = []

        # Spawn parameters
        self.spawn_interval = max(1, int(fps * 0.15))
        self.next_spawn_frame = 0
        self.spawn_index = 0

        # Pre-load and normalize all meshes
        print("  Pre-loading meshes...")
        self.meshes = []
        for i, stl_file in enumerate(stl_files):
            if i % 10 == 0:
                print(f"    Loading {i+1}/{len(stl_files)}...")
            mesh = trimesh.load(stl_file, force='mesh', process=False)
            normalize_mesh(mesh)
            self.meshes.append(mesh)

    def spawn_object(self):
        """Spawn a new falling object."""
        if self.spawn_index >= len(self.meshes):
            return

        margin = 200
        x = random.uniform(margin, self.width - margin)
        y = self.height + 150

        scale = random.uniform(45.0, 60.0)

        result = add_falling_mesh(
            self.space, self.meshes[self.spawn_index], x, y, scale
        )

        if result is not None:
            body, shape, obj_scale = result
            self.objects.append((body, shape, self.meshes[self.spawn_index], obj_scale))

        self.spawn_index += 1

    def update(self, frame):
        """Update physics."""
        if frame >= self.next_spawn_frame and self.spawn_index < len(self.meshes):
            self.spawn_object()
            self.next_spawn_frame = frame + self.spawn_interval

        for _ in range(4):
            self.space.step(self.dt)

    def render_3d_mesh_to_2d(self, mesh: trimesh.Trimesh, x: float, y: float,
                            angle: float, scale: float) -> np.ndarray:
        """
        Render a 3D mesh to 2D image at specified position.

        Returns RGBA image array.
        """
        # Create small figure for this mesh
        fig = plt.figure(figsize=(2, 2), dpi=50)
        ax = fig.add_subplot(111, projection='3d')

        # Compute lighting
        lighting = compute_mesh_lighting(mesh, self.light_direction)
        base_color = np.array(self.color)
        face_colors = base_color * lighting[:, np.newaxis]
        face_colors = np.clip(face_colors, 0, 1)

        # Get vertices and apply rotation around Z axis
        vertices = mesh.vertices.copy()
        cos_a = np.cos(angle)
        sin_a = np.sin(angle)
        rotation_matrix = np.array([
            [cos_a, -sin_a, 0],
            [sin_a, cos_a, 0],
            [0, 0, 1]
        ])
        vertices = vertices @ rotation_matrix.T

        # Create mesh collection
        mesh_collection = Poly3DCollection(
            vertices[mesh.faces],
            facecolors=face_colors,
            edgecolors='none',
            alpha=1.0,
            linewidths=0
        )

        ax.add_collection3d(mesh_collection)

        # Set view
        ax.set_xlim([-1, 1])
        ax.set_ylim([-1, 1])
        ax.set_zlim([-1, 1])
        ax.view_init(elev=20, azim=45)
        ax.set_axis_off()
        ax.set_box_aspect([1, 1, 1])

        # Render to buffer
        fig.patch.set_alpha(0)
        ax.set_facecolor('none')
        fig.tight_layout(pad=0)

        buf = io.BytesIO()
        plt.savefig(buf, format='png', transparent=True, bbox_inches='tight', pad_inches=0, dpi=50)
        buf.seek(0)
        plt.close(fig)

        # Load as PIL image
        img = Image.open(buf)
        img_array = np.array(img)

        return img_array

    def render_frame(self, width: int, height: int, frame: int) -> np.ndarray:
        """Render complete frame with all objects."""
        # Create blank RGBA canvas
        canvas = np.zeros((height, width, 4), dtype=np.uint8)

        # Render each object
        for body, shape, mesh, obj_scale in self.objects:
            if -300 < body.position.y < height + 300:
                # Render 3D mesh
                mesh_img = self.render_3d_mesh_to_2d(
                    mesh, body.position.x, body.position.y,
                    body.angle, obj_scale
                )

                # Calculate size and position on canvas
                mesh_h, mesh_w = mesh_img.shape[:2]
                size = int(obj_scale * 2)
                mesh_img_resized = np.array(Image.fromarray(mesh_img).resize(
                    (size, size), Image.Resampling.LANCZOS
                ))

                # Position on canvas
                cx = int(body.position.x)
                cy = int(height - body.position.y)  # Flip Y

                # Calculate bounds
                x1 = max(0, cx - size//2)
                y1 = max(0, cy - size//2)
                x2 = min(width, cx + size//2)
                y2 = min(height, cy + size//2)

                mx1 = max(0, size//2 - cx)
                my1 = max(0, size//2 - cy)
                mx2 = mx1 + (x2 - x1)
                my2 = my1 + (y2 - y1)

                if x2 > x1 and y2 > y1:
                    # Alpha composite
                    mesh_slice = mesh_img_resized[my1:my2, mx1:mx2]
                    canvas_slice = canvas[y1:y2, x1:x2]

                    alpha = mesh_slice[:, :, 3:4] / 255.0
                    canvas[y1:y2, x1:x2] = (
                        mesh_slice * alpha + canvas_slice * (1 - alpha)
                    ).astype(np.uint8)

        return canvas


def create_animation(stl_files: List[Path], output_path: Path, color: tuple,
                    width: int = 1920, height: int = 1080, fps: int = 24,
                    duration: float = 8.0, seed: int = 42):
    """Create the falling STLs animation as GIF."""
    print(f"\nCreating falling STLs animation...")
    print(f"  Resolution: {width}x{height}")
    print(f"  Duration: {duration}s @ {fps} fps")
    print(f"  Total frames: {int(duration * fps)}")
    print(f"  Output: {output_path}")

    # Create animation object
    anim = FallingSTLAnimation(
        stl_files, width, height, color, fps, duration, seed
    )

    # Render frames
    frames = []
    print("\n  Rendering frames...")

    for frame in range(anim.total_frames):
        if frame % 5 == 0 or frame == anim.total_frames - 1:
            print(f"    Frame {frame+1}/{anim.total_frames}...")

        anim.update(frame)
        canvas = anim.render_frame(width, height, frame)

        # Convert to PIL
        pil_img = Image.fromarray(canvas, 'RGBA')
        frames.append(pil_img)

    # Save as animated GIF
    print(f"\n  Saving animated GIF...")
    frames[0].save(
        output_path,
        save_all=True,
        append_images=frames[1:],
        duration=int(1000/fps),
        loop=0,
        disposal=2,
        optimize=False
    )

    print(f"✓ Animation saved: {output_path}")
    print(f"  File size: {output_path.stat().st_size / 1024 / 1024:.2f} MB")


def main():
    parser = argparse.ArgumentParser(
        description="Create falling 3D STLs animation with physics as transparent GIF"
    )
    parser.add_argument("--data-dir", type=str, default="data")
    parser.add_argument("--output", type=str, default="outputs/visualization/falling_stls.gif")
    parser.add_argument("--color", type=str, default="#4daae2")
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--height", type=int, default=1080)
    parser.add_argument("--fps", type=int, default=24)
    parser.add_argument("--duration", type=float, default=8.0)
    parser.add_argument("--num-objects", type=int, default=40)
    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    color_rgb = hex_to_rgb(args.color)
    print(f"Using color: {args.color} -> RGB{color_rgb}")

    print("\n" + "="*80)
    stl_files = find_random_stl_files(data_dir, n=args.num_objects, seed=args.seed)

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
