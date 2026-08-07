from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, cast

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

from flowtaxi.ml.sampling import sample_trajectory
from flowtaxi.serving.model_registry import ModelBundle


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate animated demo GIF visualizing FlowTaxi ODE particle trajectory."
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=Path("models/production"),
        help="Path to production model directory containing safetensors and metadata.",
    )
    parser.add_argument(
        "--target-hour",
        type=int,
        default=18,
        help="Target weekday hour (0-23) to condition the flow matching model.",
    )
    parser.add_argument(
        "--n-samples",
        type=int,
        default=1200,
        help="Number of particles to sample for the animation.",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=48,
        help="Number of ODE steps for integration trajectory.",
    )
    parser.add_argument(
        "--solver",
        type=str,
        default="midpoint",
        choices=["euler", "midpoint", "rk4"],
        help="ODE solver algorithm.",
    )
    parser.add_argument(
        "--out-path",
        type=Path,
        default=Path("docs/assets/demo.gif"),
        help="Output filepath for generated GIF asset.",
    )
    parser.add_argument(
        "--fps",
        type=int,
        default=12,
        help="Frames per second for the output GIF animation.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducible initial Gaussian noise.",
    )

    args = parser.parse_args()

    if not (0 <= args.target_hour <= 23):
        parser.error("--target-hour must be in range [0, 23].")
    if args.n_samples <= 0:
        parser.error("--n-samples must be strictly positive.")
    if args.steps <= 0:
        parser.error("--steps must be strictly positive.")
    if args.fps <= 0:
        parser.error("--fps must be strictly positive.")

    return args


def generate_demo_gif(args: argparse.Namespace) -> None:
    device = torch.device("cpu")
    print(f"Loading ModelBundle from {args.model_dir}...")
    bundle = ModelBundle.load(args.model_dir, device=device)

    print(
        f"Sampling trajectory for hour {args.target_hour:02d}:00 "
        f"({args.n_samples} samples, {args.steps} steps, solver={args.solver})..."
    )
    trajectory_tensor = sample_trajectory(
        bundle.model,
        target_hour=args.target_hour,
        n_samples=args.n_samples,
        steps=args.steps,
        solver=args.solver,
        device=device,
        seed=args.seed,
        trajectory_stride=1,
    )  # Shape: (steps + 1, n_samples, 2)

    trajectory_norm = trajectory_tensor.numpy()
    n_frames = trajectory_norm.shape[0]

    # Convert all frames to geographic (lon, lat)
    trajectory_lonlat = np.zeros_like(trajectory_norm)
    for t_idx in range(n_frames):
        trajectory_lonlat[t_idx] = bundle.normalizer.normalized_to_lonlat(trajectory_norm[t_idx])

    # Fetch reference ground truth points for target hour
    ref_points = bundle.reference_points_for_hour(args.target_hour, n_points=1500, seed=args.seed)

    # Plot styling settings
    bg_color = "#0B0F19"
    text_color = "#F3F4F6"
    ref_color = "#374151"  # Muted dark gray

    # Lon / Lat plot bounds focused on Manhattan
    lon_min, lon_max = -74.04, -73.90
    lat_min, lat_max = 40.69, 40.88

    args.out_path.parent.mkdir(parents=True, exist_ok=True)

    images: list[Image.Image] = []

    print(f"Rendering {n_frames} animation frames...")
    plt.style.use("dark_background")

    for i in range(n_frames):
        t_val = i / (n_frames - 1)

        fig, ax = plt.subplots(figsize=(5.5, 6.5), dpi=80)
        fig.patch.set_facecolor(bg_color)
        ax.set_facecolor(bg_color)

        # Plot held-out reference points background context
        if ref_points.shape[0] > 0:
            ax.scatter(
                ref_points[:, 0],
                ref_points[:, 1],
                c=ref_color,
                s=4,
                alpha=0.35,
                label="Actual Demand (Held-Out Test)",
                zorder=1,
            )

        # Interpolate color from t=0 (sky blue) to t=1 (orange/amber)
        # Compute individual particle color tint
        r_start, g_start, b_start = 0.22, 0.74, 0.97
        r_end, g_end, b_end = 0.98, 0.45, 0.09
        cur_color = (
            r_start + t_val * (r_end - r_start),
            g_start + t_val * (g_end - g_start),
            b_start + t_val * (b_end - b_start),
        )

        current_lonlat = trajectory_lonlat[i]
        ax.scatter(
            current_lonlat[:, 0],
            current_lonlat[:, 1],
            c=[cur_color],
            s=8,
            alpha=0.85,
            edgecolors="none",
            label=f"Generated Flow Particles (t={t_val:.2f})",
            zorder=2,
        )

        ax.set_xlim(lon_min, lon_max)
        ax.set_ylim(lat_min, lat_max)

        ax.set_title(
            f"FlowTaxi: Conditional Flow Matching\nTarget Weekday Hour {args.target_hour:02d}:00",
            fontsize=13,
            fontweight="bold",
            color=text_color,
            pad=12,
        )

        # Subtitle / Progress text
        ax.text(
            0.03,
            0.95,
            f"Flow Time t = {t_val:.2f}\nStep {i}/{n_frames - 1} ({args.solver})",
            transform=ax.transAxes,
            fontsize=10,
            color="#E5E7EB",
            bbox={
                "boxstyle": "round,pad=0.4",
                "facecolor": "#1F2937",
                "alpha": 0.8,
                "edgecolor": "none",
            },
            verticalalignment="top",
            zorder=3,
        )

        ax.set_xlabel("Longitude", color="#9CA3AF", fontsize=9)
        ax.set_ylabel("Latitude", color="#9CA3AF", fontsize=9)
        ax.tick_params(colors="#6B7280", labelsize=8)
        for spine in ax.spines.values():
            spine.set_color("#1F2937")

        fig.subplots_adjust(left=0.12, right=0.95, top=0.88, bottom=0.08)

        # Draw canvas and extract RGB buffer using canvas buffer method compatible with modern matplotlib
        fig.canvas.draw()
        canvas_any = cast(Any, fig.canvas)
        rgba_buffer = np.asarray(canvas_any.buffer_rgba())
        pil_img = Image.fromarray(rgba_buffer).convert("RGB")
        images.append(pil_img)

        plt.close(fig)

    print(f"Saving GIF animation to {args.out_path} at {args.fps} FPS...")
    duration_ms = int(1000 / args.fps)

    # Save animated GIF using PIL with palette optimization
    images[0].save(
        args.out_path,
        save_all=True,
        append_images=images[1:],
        duration=duration_ms,
        loop=0,
        optimize=True,
    )

    size_bytes = args.out_path.stat().st_size
    size_mb = size_bytes / (1024 * 1024)
    print(f"Successfully generated {args.out_path} ({size_mb:.2f} MB).")


def main() -> None:
    args = parse_args()
    try:
        generate_demo_gif(args)
    except Exception as exc:
        print(f"Error generating demo GIF: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
