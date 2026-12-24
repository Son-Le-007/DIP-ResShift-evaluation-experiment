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
    out_dir: Path,
    metrics_dir: Path,
    scale: int,
    model_cfg: ModelConfig,
    seed: int = 42,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)

    script = resshift_repo / "inference_resshift.py"
    cmd = [
        sys.executable,
        str(script),
        "-i", str(lr_dir),
        "-o", str(out_dir),
        "--task", model_cfg.task,
        "--scale", str(scale),
        "--chop_size", str(model_cfg.chop_size),
        "--chop_stride", str(model_cfg.chop_stride),
        "--bs", str(model_cfg.batch_size),
        "--seed", str(seed),
    ]
    if model_cfg.version:
        cmd.extend(["-v", model_cfg.version])

    t0 = time.perf_counter()
    subprocess.run(cmd, cwd=resshift_repo, check=True)
    elapsed = time.perf_counter() - t0

    num_images = len(list(lr_dir.glob("*.png")))
    timing = {
        "method": f"resshift ({model_cfg.task})",
        "version": model_cfg.version,
        "seed": seed,
        "num_images": num_images,
        "scale": scale,
        "total_wall_seconds_including_model_startup": elapsed,
        "avg_wall_seconds_per_image_including_model_startup": elapsed / max(1, num_images),
    }
    (metrics_dir / f"resshift_timing_x{scale}.json").write_text(json.dumps(timing, indent=2), encoding="utf-8")