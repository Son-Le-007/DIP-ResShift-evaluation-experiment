
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

from .config import ModelConfig


def run_resshift_inference(
    resshift_repo: Path,
    lr_dir: Path,
    output_dir: Path,
    metrics_dir: Path,
    scale: int,
    model: ModelConfig,
    seed: int = 42,
    chop_size: int | None = None,
    chop_stride: int | None = None,
    batch_size: int | None = None,
) -> None:
    """Run ResShift inference and record execution time."""

    # Validate optional inference parameters.
    if chop_size is not None and chop_size not in (64, 256, 512):
        raise ValueError("--chop-size must be one of: 64, 256, 512.")

    if chop_stride is not None and chop_stride <= 0:
        raise ValueError("--chop-stride must be a positive integer.")

    if batch_size is not None and batch_size <= 0:
        raise ValueError("--batch-size must be a positive integer.")

    # Prepare output directories and inference script.
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)

    script = resshift_repo / "inference_resshift.py"

    # Build the ResShift inference command.
    cmd = [
        sys.executable,
        str(script),
        "-i", str(lr_dir),
        "-o", str(output_dir),
        "--task", model.task,
        "--scale", str(scale),
        "--seed", str(seed),
    ]

    if model.version:
        cmd.extend(["-v", model.version])

    if chop_size is not None:
        cmd.extend(["--chop_size", str(chop_size)])

    if chop_stride is not None:
        cmd.extend(["--chop_stride", str(chop_stride)])

    if batch_size is not None:
        cmd.extend(["--bs", str(batch_size)])

    # Execute inference and measure elapsed wall-clock time.
    t0 = time.perf_counter()
    subprocess.run(cmd, cwd=resshift_repo, check=True)
    elapsed = time.perf_counter() - t0

    # Calculate runtime statistics.
    num_images = len(list(lr_dir.glob("*.png")))
    timing = {
        "method": f"resshift ({model.task})",
        "version": model.version,
        "seed": seed,
        "num_images": num_images,
        "scale": scale,
        "total_wall_seconds_including_model_startup": elapsed,
        "avg_wall_seconds_per_image_including_model_startup": elapsed / max(1, num_images),
    }

    # Save runtime statistics as JSON.
    (metrics_dir / f"resshift_timing_x{scale}.json").write_text(
        json.dumps(timing, indent=2),
        encoding="utf-8",
    )
