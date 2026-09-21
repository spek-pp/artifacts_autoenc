#!/usr/bin/env python3
"""
Create animation of 3D STL meshes falling in pure 2D (no depth).

FIXES:
- Orthographic projection (no perspective, no size changes)
- Completely solid/opaque objects
- True 2D - no Y-axis depth, only X (left-right) and Z (up-down)
- Objects pile up ON TOP of each other, not behind

Usage:
    python scripts/create_falling_stls_animation_v7.py \
        --output outputs/visualization/falling_stls.gif \
        --color "#4daae2" \
        --duration 10 \
        --fps 24
"""

import argparse
import numpy as np
import trimesh
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from pathlib import Path
import random
from typing import List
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
    """Find n random STL files."""
    empirical_dir = data_dir / 'empirical'
    all_stls = list(empirical_dir.rglob('*.stl'))

    random.seed(seed)
    selected = random.sample(all_stls, min(n, len(all_stls)))

    print(f"Selected {len(selected)} random STL files")
    return selected


def normalize_mesh(mesh: trimesh.Trimesh):
    """Center and normalize mesh."""
    if mesh.is_watertight:
        mesh.fix_normals()

    mesh.vertices -= mesh.vertices.mean(axis=0)
    max_radius = np.linalg.norm(mesh.vertices, axis=1).max()
    if max_radius > 1e-8:
        mesh.vertices /= max_radius


def compute_mesh_lighting(mesh: trimesh.Trimesh, light_direction: np.ndarray) -> np.ndarray:
    """Compute lighting per face."""
    if not hasattr(mesh, 'face_normals') or mesh.face_normals is None:
        mesh.fix_normals()

    if mesh.is_watertight:
        mesh.fix_normals()

    lighting = np.dot(mesh.face_normals, light_direction)
    lighting = np.abs(lighting)

    ambient = 0.45
    diffuse = 0.55
    lighting = np.clip(lighting, 0, 1)
    lighting = ambient + diffuse * lighting

    return lighting


def render_mesh_sprite_orthographic(mesh: trimesh.Trimesh, color: tuple,
                                     light_direction: np.ndarray) -> np.ndarray:
    """
    Render mesh with ORTHOGRAPHIC projection - no perspective, no size change.

    Returns: RGBA image array, fully opaque where mesh exists.
    """
    size = 600
    dpi = 150
    fig = plt.figure(figsize=(size/dpi, size/dpi), dpi=dpi, facecolor='none')
    ax = fig.add_subplot(111, projection='3d')

    # Compute lighting
    lighting = compute_mesh_lighting(mesh, light_direction)
    base_color = np.array(color)
    face_colors = base_color * lighting[:, np.newaxis]
    face_colors = np.clip(face_colors, 0, 1)

    # Create FULLY OPAQUE mesh
    mesh_collection = Poly3DCollection(
        mesh.vertices[mesh.faces],
        facecolors=face_colors,
        edgecolors='none',
        alpha=1.0,  # FULLY OPAQUE
        linewidths=0,
        shade=False  # Don't apply automatic shading
    )

    ax.add_collection3d(mesh_collection)

    # ORTHOGRAPHIC projection - no perspective!
    ax.set_proj_type('ortho')  # KEY: This prevents size changes

    # Set view
    ax.set_xlim([-1.3, 1.3])
    ax.set_ylim([-1.3, 1.3])
    ax.set_zlim([-1.3, 1.3])
    ax.view_init(elev=15, azim=45)
    ax.set_axis_off()
    ax.set_box_aspect([1, 1, 1])
    ax.set_facecolor('none')
    fig.patch.set_alpha(0)

    plt.subplots_adjust(left=0, right=1, top=1, bottom=0, wspace=0, hspace=0)

    # Render
    buf = io.BytesIO()
    plt.savefig(buf, format='png', transparent=True, bbox_inches='tight',
                pad_inches=0, dpi=dpi, facecolor='none')
    buf.seek(0)
    plt.close(fig)

    img = Image.open(buf)
    img_array = np.array(img)

    # Ensure fully opaque where there's content
    # Set alpha to 255 wherever there's any color
    alpha_mask = img_array[:, :, 3] > 0
    img_array[alpha_mask, 3] = 255  # Fully opaque

    return img_array


def get_mesh_2d_hull(mesh: trimesh.Trimesh) -> np.ndarray:
    """Get 2D hull for physics (X-Z plane only, no Y depth)."""
    vertices = mesh.vertices.copy()
    # Use X and Z only (left-right and up-down on screen)
    # Ignore Y (depth into screen)
    points_2d = vertices[:, [0, 2]]  # X and Z, not X and Y

    try:
        hull = ConvexHull(points_2d)
        hull_points = points_2d[hull.vertices]
    except:
        min_xz = points_2d.min(axis=0)
        max_xz = points_2d.max(axis=0)
        hull_points = np.array([
            min_xz,
            [max_xz[0], min_xz[1]],
            max_xz,
            [min_xz[0], max_xz[1]]
        ])

    return hull_points


def create_physics_world(width: float = 1920, height: float = 1080):
    """Create physics space (pure 2D - X and Z only)."""
    space = pymunk.Space()
    space.gravity = (0, -2200)  # Z-axis gravity (down on screen)

    # Ground at z=0 (bottom of screen)
    ground = pymunk.Segment(space.static_body, (0, 0), (width, 0), 5)
    ground.friction = 0.98
    ground.elasticity = 0.02

    # Side walls
    left_wall = pymunk.Segment(space.static_body, (0, 0), (0, height), 5)
    left_wall.friction = 0.98
    left_wall.elasticity = 0.02

    right_wall = pymunk.Segment(space.static_body, (width, 0), (width, height), 5)
    right_wall.friction = 0.98
    right_wall.elasticity = 0.02

    space.add(ground, left_wall, right_wall)

    return space


def add_falling_mesh(space: pymunk.Space, hull_normalized: np.ndarray,
                     start_x: float, start_z: float, scale: float):
    """Add object to 2D physics (X-Z plane only)."""
    hull_scaled = hull_normalized * scale
    hull_points_list = [tuple(p) for p in hull_scaled]

    area = np.abs(np.sum(hull_scaled[:-1, 0] * hull_scaled[1:, 1] -
                        hull_scaled[1:, 0] * hull_scaled[:-1, 1])) / 2
    mass = max(5.0, area / 400.0)

    try:
        moment = pymunk.moment_for_poly(mass, hull_points_list)
    except:
        moment = mass * 1000

    body = pymunk.Body(mass, moment)
    body.position = start_x, start_z  # X and Z (left-right, up-down)
    body.angle = random.uniform(0, 2 * np.pi)
    body.velocity = (random.uniform(-80, 80), random.uniform(-120, 0))
    body.angular_velocity = random.uniform(-3, 3)

    try:
        shape = pymunk.Poly(body, hull_points_list)
        shape.friction = 0.98
        shape.elasticity = 0.01
    except:
        return None

    space.add(body, shape)

    return body, shape


class FallingSTLAnimation:
    """Animation in pure 2D (no depth)."""

    def __init__(self, stl_files: List[Path], width: int = 1920, height: int = 1080,
                 color: tuple = (0.3, 0.67, 0.89), fps: int = 24,
                 duration: float = 10.0, spawn_duration: float = 6.0, seed: int = 42):
        self.width = width
        self.height = height
        self.color = color
        self.fps = fps
        self.duration = duration
        self.spawn_duration = spawn_duration
        self.total_frames = int(duration * fps)

        random.seed(seed)
        np.random.seed(seed)

        # Physics (2D only - X and Z)
        self.space = create_physics_world(width, height)
        self.dt = 1.0 / (fps * 8)

        # Light from front-above
        light_azim_rad = np.deg2rad(0)
        light_elev_rad = np.deg2rad(50)
        self.light_direction = np.array([
            np.cos(light_elev_rad) * np.cos(light_azim_rad),
            np.cos(light_elev_rad) * np.sin(light_azim_rad),
            np.sin(light_elev_rad)
        ])
        self.light_direction /= np.linalg.norm(self.light_direction)

        # FIXED SIZE - all objects identical size
        self.OBJECT_SCALE = 70.0  # Physics scale
        self.DISPLAY_SIZE = 450   # Display size (constant)

        # Pre-load meshes
        print("  Pre-loading and rendering meshes (orthographic projection)...")
        self.mesh_sprites = []
        self.mesh_hulls = []

        for i, stl_file in enumerate(stl_files):
            if i % 5 == 0:
                print(f"    Processing {i+1}/{len(stl_files)}...")

            mesh = trimesh.load(stl_file, force='mesh', process=False)
            normalize_mesh(mesh)

            # Render with ORTHOGRAPHIC projection
            sprite = render_mesh_sprite_orthographic(mesh, color, self.light_direction)

            # Get 2D hull (X-Z plane)
            hull = get_mesh_2d_hull(mesh)

            self.mesh_sprites.append(sprite)
            self.mesh_hulls.append(hull)

        # Objects: (body, shape, sprite_index, spawn_order)
        self.objects = []

        # Spawn timing
        spawn_frames = int(spawn_duration * fps)
        self.spawn_interval = max(1, spawn_frames // len(stl_files))
        self.next_spawn_frame = 0
        self.spawn_index = 0

        print(f"  Will spawn {len(stl_files)} objects over {spawn_duration}s")
        print(f"  Then {duration - spawn_duration}s settling")

    def spawn_object(self):
        """Spawn new object."""
        if self.spawn_index >= len(self.mesh_sprites):
            return

        margin = 300
        x = random.uniform(margin, self.width - margin)
        z = self.height + 250  # Start above screen

        # FIXED SCALE
        result = add_falling_mesh(
            self.space, self.mesh_hulls[self.spawn_index], x, z, self.OBJECT_SCALE
        )

        if result is not None:
            body, shape = result
            self.objects.append((body, shape, self.spawn_index, self.spawn_index))

        self.spawn_index += 1

    def update(self, frame):
        """Update physics."""
        spawn_frame_limit = int(self.spawn_duration * self.fps)

        if (frame >= self.next_spawn_frame and
            self.spawn_index < len(self.mesh_sprites) and
            frame < spawn_frame_limit):
            self.spawn_object()
            self.next_spawn_frame = frame + self.spawn_interval

        # Step physics
        for _ in range(8):
            self.space.step(self.dt)

    def render_frame(self, frame: int) -> np.ndarray:
        """Render frame."""
        canvas = np.zeros((self.height, self.width, 4), dtype=np.uint8)

        # Sort by spawn order (painter's algorithm)
        sorted_objects = sorted(self.objects, key=lambda x: x[3])

        for body, shape, sprite_idx, spawn_order in sorted_objects:
            if -600 < body.position.y < self.height + 600:
                sprite = self.mesh_sprites[sprite_idx]

                # Rotate sprite by physics angle (around Z-axis rotation)
                angle_deg = -np.rad2deg(body.angle)
                rotated_sprite = scipy_rotate(sprite, angle_deg, reshape=True,
                                             order=1, mode='constant', cval=0)

                # FIXED SIZE - no variation based on position
                sprite_h, sprite_w = rotated_sprite.shape[:2]
                aspect = sprite_w / sprite_h
                new_w = int(self.DISPLAY_SIZE * aspect)
                new_h = self.DISPLAY_SIZE

                if new_w > 0 and new_h > 0:
                    rotated_sprite_pil = Image.fromarray(rotated_sprite.astype(np.uint8))
                    rotated_sprite_resized = np.array(
                        rotated_sprite_pil.resize((new_w, new_h), Image.Resampling.LANCZOS)
                    )

                    # Position on canvas
                    # body.position is (x, z) where z is up-down on screen
                    cx = int(body.position.x)  # X: left-right
                    cy = int(self.height - body.position.y)  # Z: up-down (flip for screen coords)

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
                    width: int, height: int, fps: int, duration: float,
                    spawn_duration: float, seed: int):
    """Create animation."""
    print(f"\nCreating 2D falling STLs animation (no depth, orthographic)...")
    print(f"  Resolution: {width}x{height}")
    print(f"  Duration: {duration}s @ {fps} fps")
    print(f"  Spawn period: {spawn_duration}s, Settle period: {duration-spawn_duration}s")

    anim = FallingSTLAnimation(
        stl_files, width, height, color, fps, duration, spawn_duration, seed
    )

    frames = []
    print("\n  Rendering frames...")

    for frame in range(anim.total_frames):
        if frame % 10 == 0 or frame == anim.total_frames - 1:
            print(f"    Frame {frame+1}/{anim.total_frames}...")

        anim.update(frame)
        canvas = anim.render_frame(frame)

        pil_img = Image.fromarray(canvas, 'RGBA')
        frames.append(pil_img)

    print(f"\n  Saving GIF to {output_path}...")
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
    parser = argparse.ArgumentParser(description="2D falling STLs (orthographic, no depth)")
    parser.add_argument("--data-dir", type=str, default="data")
    parser.add_argument("--output", type=str, default="outputs/visualization/falling_stls.gif")
    parser.add_argument("--color", type=str, default="#4daae2")
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--height", type=int, default=1080)
    parser.add_argument("--fps", type=int, default=24)
    parser.add_argument("--duration", type=float, default=10.0)
    parser.add_argument("--spawn-duration", type=float, default=6.0)
    parser.add_argument("--num-objects", type=int, default=50)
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
        spawn_duration=args.spawn_duration,
        seed=args.seed
    )

    print("="*80)
    print("✓ ANIMATION COMPLETE!")
    print("="*80)


if __name__ == "__main__":
    main()
