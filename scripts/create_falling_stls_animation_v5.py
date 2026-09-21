#!/usr/bin/env python3
"""
Create an animation of actual 3D STL meshes falling and stacking with realistic physics.

Optimized version with pre-rendering and sprite rotation.

Usage:
    python scripts/create_falling_stls_animation_v5.py \
        --output outputs/visualization/falling_stls.gif \
        --color "#4daae2" \
        --duration 8 \
        --fps 24
"""

import argparse
import numpy as np
import trimesh
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from pathlib import Path
import random
from typing import List, Dict
import pymunk
from scipy.spatial import ConvexHull
from PIL import Image
import io
from scipy.ndimage import rotate as scipy_rotate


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
    # Fix normals first
    if mesh.is_watertight:
        mesh.fix_normals()

    # Center and normalize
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

    ambient = 0.35
    diffuse = 0.65
    lighting = np.clip(lighting, 0, 1)
    lighting = ambient + diffuse * lighting

    return lighting


def render_mesh_sprite(mesh: trimesh.Trimesh, color: tuple, light_direction: np.ndarray,
                       size: int = 256) -> np.ndarray:
    """
    Render a mesh as a sprite (RGBA image).

    Args:
        mesh: Trimesh object (already normalized)
        color: RGB color tuple
        light_direction: Light direction vector
        size: Output size in pixels

    Returns:
        RGBA image array
    """
    # Create figure
    dpi = 100
    fig = plt.figure(figsize=(size/dpi, size/dpi), dpi=dpi, facecolor='none')
    ax = fig.add_subplot(111, projection='3d')

    # Compute lighting
    lighting = compute_mesh_lighting(mesh, light_direction)
    base_color = np.array(color)
    face_colors = base_color * lighting[:, np.newaxis]
    face_colors = np.clip(face_colors, 0, 1)

    # Create mesh collection
    mesh_collection = Poly3DCollection(
        mesh.vertices[mesh.faces],
        facecolors=face_colors,
        edgecolors='none',
        alpha=1.0,
        linewidths=0
    )

    ax.add_collection3d(mesh_collection)

    # Set view
    ax.set_xlim([-1.2, 1.2])
    ax.set_ylim([-1.2, 1.2])
    ax.set_zlim([-1.2, 1.2])
    ax.view_init(elev=15, azim=45)
    ax.set_axis_off()
    ax.set_box_aspect([1, 1, 1])
    ax.set_facecolor('none')
    fig.patch.set_alpha(0)

    # Remove margins
    plt.subplots_adjust(left=0, right=1, top=1, bottom=0, wspace=0, hspace=0)

    # Render to buffer
    buf = io.BytesIO()
    plt.savefig(buf, format='png', transparent=True, bbox_inches='tight',
                pad_inches=0, dpi=dpi)
    buf.seek(0)
    plt.close(fig)

    # Load as array
    img = Image.open(buf)
    img_array = np.array(img)

    return img_array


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
    """Create pymunk physics space."""
    space = pymunk.Space()
    space.gravity = (0, -1800)

    # Ground at bottom (y=0)
    ground = pymunk.Segment(space.static_body, (0, 0), (width, 0), 5)
    ground.friction = 0.96
    ground.elasticity = 0.05

    # Side walls
    left_wall = pymunk.Segment(space.static_body, (0, 0), (0, height), 5)
    left_wall.friction = 0.96
    left_wall.elasticity = 0.05

    right_wall = pymunk.Segment(space.static_body, (width, 0), (width, height), 5)
    right_wall.friction = 0.96
    right_wall.elasticity = 0.05

    space.add(ground, left_wall, right_wall)

    return space


def add_falling_mesh(space: pymunk.Space, hull_normalized: np.ndarray, start_x: float,
                     start_y: float, scale: float = 50.0):
    """Add a falling object to physics."""

    hull_scaled = hull_normalized * scale
    hull_points_list = [tuple(p) for p in hull_scaled]

    # Calculate mass
    area = np.abs(np.sum(hull_scaled[:-1, 0] * hull_scaled[1:, 1] -
                        hull_scaled[1:, 0] * hull_scaled[:-1, 1])) / 2
    mass = max(3.0, area / 600.0)

    try:
        moment = pymunk.moment_for_poly(mass, hull_points_list)
    except:
        moment = mass * 1000

    # Create body
    body = pymunk.Body(mass, moment)
    body.position = start_x, start_y
    body.angle = random.uniform(0, 2 * np.pi)
    body.velocity = (random.uniform(-120, 120), random.uniform(-80, 0))
    body.angular_velocity = random.uniform(-5, 5)

    # Create shape
    try:
        shape = pymunk.Poly(body, hull_points_list)
        shape.friction = 0.96
        shape.elasticity = 0.04
    except:
        return None

    space.add(body, shape)

    return body, shape


class FallingSTLAnimation:
    """Animation of falling 3D STL meshes."""

    def __init__(self, stl_files: List[Path], width: int = 1920, height: int = 1080,
                 color: tuple = (0.3, 0.67, 0.89), fps: int = 24,
                 duration: float = 8.0, seed: int = 42):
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
        self.dt = 1.0 / (fps * 5)

        # Light direction
        light_azim_rad = np.deg2rad(0)
        light_elev_rad = np.deg2rad(50)
        self.light_direction = np.array([
            np.cos(light_elev_rad) * np.cos(light_azim_rad),
            np.cos(light_elev_rad) * np.sin(light_azim_rad),
            np.sin(light_elev_rad)
        ])
        self.light_direction /= np.linalg.norm(self.light_direction)

        # Pre-load, normalize, and render all meshes
        print("  Pre-loading and rendering meshes...")
        self.mesh_sprites = []
        self.mesh_hulls = []

        for i, stl_file in enumerate(stl_files):
            if i % 5 == 0:
                print(f"    Processing {i+1}/{len(stl_files)}...")

            mesh = trimesh.load(stl_file, force='mesh', process=False)
            normalize_mesh(mesh)

            # Render sprite
            sprite = render_mesh_sprite(mesh, color, self.light_direction, size=256)

            # Get physics hull
            hull = get_mesh_2d_hull(mesh)

            self.mesh_sprites.append(sprite)
            self.mesh_hulls.append(hull)

        # Objects: (body, shape, sprite_index, scale)
        self.objects = []

        # Spawn parameters
        self.spawn_interval = max(1, int(fps * 0.15))
        self.next_spawn_frame = 0
        self.spawn_index = 0

    def spawn_object(self):
        """Spawn a new falling object."""
        if self.spawn_index >= len(self.mesh_sprites):
            return

        margin = 250
        x = random.uniform(margin, self.width - margin)
        y = self.height + 200

        scale = random.uniform(50.0, 70.0)

        result = add_falling_mesh(
            self.space, self.mesh_hulls[self.spawn_index], x, y, scale
        )

        if result is not None:
            body, shape = result
            self.objects.append((body, shape, self.spawn_index, scale))

        self.spawn_index += 1

    def update(self, frame):
        """Update physics."""
        if frame >= self.next_spawn_frame and self.spawn_index < len(self.mesh_sprites):
            self.spawn_object()
            self.next_spawn_frame = frame + self.spawn_interval

        for _ in range(5):
            self.space.step(self.dt)

    def render_frame(self, frame: int) -> np.ndarray:
        """Render complete frame."""
        # Create blank RGBA canvas
        canvas = np.zeros((self.height, self.width, 4), dtype=np.uint8)

        # Render each object
        for body, shape, sprite_idx, obj_scale in self.objects:
            if -400 < body.position.y < self.height + 400:
                # Get sprite
                sprite = self.mesh_sprites[sprite_idx]

                # Rotate sprite based on physics angle
                angle_deg = -np.rad2deg(body.angle)  # Negative for correct direction
                rotated_sprite = scipy_rotate(sprite, angle_deg, reshape=True,
                                             order=1, mode='constant', cval=0)

                # Resize based on scale (3x larger than before)
                sprite_h, sprite_w = rotated_sprite.shape[:2]
                target_size = int(obj_scale * 9)  # 3x larger scale factor for display

                if target_size > 0:
                    rotated_sprite_pil = Image.fromarray(rotated_sprite.astype(np.uint8))
                    aspect = sprite_w / sprite_h
                    new_w = int(target_size * aspect)
                    new_h = target_size

                    rotated_sprite_resized = np.array(
                        rotated_sprite_pil.resize((new_w, new_h), Image.Resampling.LANCZOS)
                    )

                    # Position on canvas
                    cx = int(body.position.x)
                    cy = int(self.height - body.position.y)  # Flip Y

                    # Calculate bounds
                    x1 = cx - new_w // 2
                    y1 = cy - new_h // 2
                    x2 = x1 + new_w
                    y2 = y1 + new_h

                    # Clip to canvas
                    cx1 = max(0, x1)
                    cy1 = max(0, y1)
                    cx2 = min(self.width, x2)
                    cy2 = min(self.height, y2)

                    if cx2 > cx1 and cy2 > cy1:
                        # Sprite slice
                        sx1 = cx1 - x1
                        sy1 = cy1 - y1
                        sx2 = sx1 + (cx2 - cx1)
                        sy2 = sy1 + (cy2 - cy1)

                        sprite_slice = rotated_sprite_resized[sy1:sy2, sx1:sx2]
                        canvas_slice = canvas[cy1:cy2, cx1:cx2]

                        # Alpha composite
                        alpha = sprite_slice[:, :, 3:4] / 255.0
                        canvas[cy1:cy2, cx1:cx2] = (
                            sprite_slice * alpha + canvas_slice * (1 - alpha)
                        ).astype(np.uint8)

        return canvas


def create_animation(stl_files: List[Path], output_path: Path, color: tuple,
                    width: int = 1920, height: int = 1080, fps: int = 24,
                    duration: float = 8.0, seed: int = 42):
    """Create the animation."""
    print(f"\nCreating falling STLs animation...")
    print(f"  Resolution: {width}x{height}")
    print(f"  Duration: {duration}s @ {fps} fps")
    print(f"  Total frames: {int(duration * fps)}")

    anim = FallingSTLAnimation(
        stl_files, width, height, color, fps, duration, seed
    )

    # Render frames
    frames = []
    print("\n  Rendering animation frames...")

    for frame in range(anim.total_frames):
        if frame % 10 == 0 or frame == anim.total_frames - 1:
            print(f"    Frame {frame+1}/{anim.total_frames}...")

        anim.update(frame)
        canvas = anim.render_frame(frame)

        pil_img = Image.fromarray(canvas, 'RGBA')
        frames.append(pil_img)

    # Save as GIF
    print(f"\n  Saving animated GIF to {output_path}...")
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
    parser = argparse.ArgumentParser(description="Falling 3D STLs animation")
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
