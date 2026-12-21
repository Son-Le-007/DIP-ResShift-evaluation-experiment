#!/usr/bin/env python3
"""Run the official pretrained ResShift bicsr inference script."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--scale", type=int, default=4)
    parser.add_argument("--chop-size", type=int, default=256)
    parser.add_argument("--chop-stride", type=int, default=224)
    parser.add_argument("--batch-size", type=int, default=1)
    args = parser.parse_args()

    root = args.project_root.resolve()
    repo = root / "external/ResShift"
    inference = repo / "inference_resshift.py"
    lr_dir = root / "experiment/data/LR"
    output_dir = root / f"experiment/results/SR/ResShift_x{args.scale}"
    metrics_dir = root / "experiment/results/metrics"

    if not inference.is_file():
        raise SystemExit(f"Official ResShift inference script not found: {inference}")
    if not list(lr_dir.glob("*.png")):
        raise SystemExit(f"No LR images found in {lr_dir}. Run prepare_data.py first.")
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)

    command = [
        sys.executable, str(inference),
        "-i", str(lr_dir), "-o", str(output_dir),
        "--task", "bicsr", "--scale", str(args.scale),
        "--chop_size", str(args.chop_size),
        "--chop_stride", str(args.chop_stride),
        "--bs", str(args.batch_size),
    ]
    print("$", " ".join(command), flush=True)
    start = time.perf_counter()
    subprocess.run(command, cwd=repo, check=True)
    elapsed = time.perf_counter() - start

    count = len(list(lr_dir.glob("*.png")))
    timing = {
        "method": "Pretrained ResShift bicsr",
        "num_images": count,
        "scale": args.scale,
        "total_wall_seconds_including_model_startup": elapsed,
        "avg_wall_seconds_per_image_including_model_startup": elapsed / count,
    }
    (metrics_dir / f"resshift_timing_x{args.scale}.json").write_text(json.dumps(timing, indent=2))
    print(f"ResShift outputs saved to {output_dir}")


if __name__ == "__main__":
    main()
