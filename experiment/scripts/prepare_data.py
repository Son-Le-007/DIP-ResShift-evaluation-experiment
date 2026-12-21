#!/usr/bin/env python3
"""Create MATLAB-bicubic LR x4 and Bicubic SR baseline images."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np


def save_rgb(path: Path, image: np.ndarray) -> None:
    image = np.clip(np.round(image * 255.0), 0, 255).astype(np.uint8)
    cv2.imwrite(str(path), cv2.cvtColor(image, cv2.COLOR_RGB2BGR))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--scale", type=int, default=4)
    args = parser.parse_args()
    if args.scale < 2:
        raise SystemExit("Scale must be >= 2.")

    root = args.project_root.resolve()
    resshift_repo = root / "external/ResShift"
    sys.path.insert(0, str(resshift_repo))
    try:
        from basicsr.utils.matlab_functions import imresize
    except ImportError as exc:
        raise SystemExit("Cannot import BasicSR. Check external/ResShift and its Python environment.") from exc

    hr_dir = root / "experiment/data/HR"
    lr_dir = root / "experiment/data/LR"
    bicubic_dir = root / f"experiment/results/SR/Bicubic_x{args.scale}"
    metrics_dir = root / "experiment/results/metrics"
    for directory in (lr_dir, bicubic_dir, metrics_dir):
        directory.mkdir(parents=True, exist_ok=True)

    images = sorted(hr_dir.glob("*.png"))
    if not images:
        raise SystemExit(f"No HR PNG images found in {hr_dir}. Run download_bsd100.py first.")

    bicubic_seconds = 0.0
    count = 0
    for path in images:
        bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise RuntimeError(f"Cannot read {path}")
        hr = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

        # Crop only bottom/right edges so HR dimensions are divisible by scale.
        h = (hr.shape[0] // args.scale) * args.scale
        w = (hr.shape[1] // args.scale) * args.scale
        hr = hr[:h, :w]

        lr = imresize(hr, 1.0 / args.scale, antialiasing=True)
        start = time.perf_counter()
        bicubic = imresize(lr, args.scale, antialiasing=False)
        bicubic_seconds += time.perf_counter() - start

        save_rgb(lr_dir / path.name, lr)
        save_rgb(bicubic_dir / path.name, bicubic)
        count += 1

    timing = {
        "method": "MATLAB-compatible bicubic interpolation",
        "num_images": count,
        "scale": args.scale,
        "total_seconds": bicubic_seconds,
        "avg_seconds_per_image": bicubic_seconds / count,
    }
    (metrics_dir / f"bicubic_timing_x{args.scale}.json").write_text(json.dumps(timing, indent=2))
    print(f"Prepared {count} images: LR={lr_dir}, Bicubic SR={bicubic_dir}")


if __name__ == "__main__":
    main()
