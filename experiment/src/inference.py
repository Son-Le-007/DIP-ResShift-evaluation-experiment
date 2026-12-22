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
) -> None:
    inference_script = resshift_repo / "inference_resshift.py"
    if not inference_script.is_file():
        raise SystemExit(f"Official ResShift inference script not found: {inference_script}")
    lr_images = sorted(lr_dir.glob("*.png"))
    if not lr_images:
        raise SystemExit(f"No LR images found in {lr_dir}. Run preprocess first.")

    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)

    cmd = [
        sys.executable,
        str(inference_script),
        "-i", str(lr_dir),
        "-o", str(output_dir),
        "--task", model.task,
        "--scale", str(scale),
        "--chop_size", str(model.chop_size),
        "--chop_stride", str(model.chop_stride),
        "--bs", str(model.batch_size),
    ]
    print("$", " ".join(cmd), flush=True)
    t0 = time.perf_counter()
    subprocess.run(cmd, cwd=resshift_repo, check=True)
    elapsed = time.perf_counter() - t0

    timing = {
        "method": f"resshift_{model.task}",
        "num_images": len(lr_images),
        "scale": scale,
        "total_wall_seconds_including_model_startup": elapsed,
        "avg_wall_seconds_per_image_including_model_startup": elapsed / len(lr_images),
    }
    (metrics_dir / f"resshift_timing_x{scale}.json").write_text(json.dumps(timing, indent=2), encoding="utf-8")