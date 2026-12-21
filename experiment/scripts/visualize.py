
#!/usr/bin/env python3
"""Create qualitative comparisons and metric plots for the BSD100 x4 experiment."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


METRICS = {
    "psnr_db": ("PSNR (dB)", "higher"),
    "ssim": ("SSIM", "higher"),
    "mse": ("MSE", "lower"),
}


def read_rgb(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError(f"Cannot read image: {path}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def save_comparisons(root: Path, scale: int, count: int) -> None:
    hr_dir = root / "experiment/data/HR"
    lr_dir = root / "experiment/data/LR"
    bicubic_dir = root / f"experiment/results/SR/Bicubic_x{scale}"
    resshift_dir = root / f"experiment/results/SR/ResShift_x{scale}"
    output_dir = root / "experiment/results/visualizations/side-by-side-comparison"
    output_dir.mkdir(parents=True, exist_ok=True)

    paths = sorted(hr_dir.glob("*.png"))[:count]
    if not paths:
        raise SystemExit(f"No HR PNG images found in {hr_dir}.")

    for path in paths:
        name = path.name
        images = [
            ("HR", read_rgb(hr_dir / name)),
            (f"LR (x{scale})", read_rgb(lr_dir / name)),
            ("Bicubic SR", read_rgb(bicubic_dir / name)),
            ("ResShift SR", read_rgb(resshift_dir / name)),
        ]

        fig, axes = plt.subplots(1, 4, figsize=(16, 4))
        for axis, (title, image) in zip(axes, images):
            axis.imshow(image)
            axis.set_title(title)
            axis.axis("off")

        fig.suptitle(Path(name).stem)
        fig.tight_layout()
        fig.savefig(
            output_dir / f"{Path(name).stem}_comparison.png",
            dpi=160,
            bbox_inches="tight",
        )
        plt.close(fig)


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def save_metric_plots(root: Path, scale: int) -> None:
    metrics_dir = root / "experiment/results/metrics"
    rows = read_rows(metrics_dir / f"per_image_metrics_x{scale}.csv")

    output_dir = root / "experiment/results/visualizations/metric-plots"
    output_dir.mkdir(parents=True, exist_ok=True)

    # Mean scores: each metric gets its own axis because their numeric scales differ.
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))

    for axis, (metric, (label, direction)) in zip(axes, METRICS.items()):
        bicubic = np.asarray([float(row[f"bicubic_{metric}"]) for row in rows])
        resshift = np.asarray([float(row[f"resshift_{metric}"]) for row in rows])

        means = [bicubic.mean(), resshift.mean()]
        stds = [bicubic.std(), resshift.std()]

        axis.bar(["Bicubic", "ResShift"], means, yerr=stds, capsize=4)
        axis.set_title(f"{label} ({'↑' if direction == 'higher' else '↓'})")
        axis.grid(axis="y", alpha=0.25)

    fig.suptitle("Mean image-quality metrics (mean ± std)")
    fig.tight_layout()
    fig.savefig(output_dir / "mean-metrics.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # Distribution plots show variation across individual test images.
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))

    for axis, (metric, (label, direction)) in zip(axes, METRICS.items()):
        bicubic = [float(row[f"bicubic_{metric}"]) for row in rows]
        resshift = [float(row[f"resshift_{metric}"]) for row in rows]

        axis.boxplot([bicubic, resshift], labels=["Bicubic", "ResShift"])
        axis.set_title(f"{label} ({'↑' if direction == 'higher' else '↓'})")
        axis.grid(axis="y", alpha=0.25)

    fig.suptitle("Per-image metric distributions")
    fig.tight_layout()
    fig.savefig(
        output_dir / "metric-distributions.png",
        dpi=180,
        bbox_inches="tight",
    )
    plt.close(fig)

    # Positive values always mean ResShift is better.
    improvements = {
        "PSNR (dB)": np.asarray([
            float(r["resshift_psnr_db"]) - float(r["bicubic_psnr_db"])
            for r in rows
        ]),
        "SSIM": np.asarray([
            float(r["resshift_ssim"]) - float(r["bicubic_ssim"])
            for r in rows
        ]),
        "MSE": np.asarray([
            float(r["bicubic_mse"]) - float(r["resshift_mse"])
            for r in rows
        ]),
    }

    fig, axes = plt.subplots(1, 3, figsize=(13, 4))

    for axis, (label, values) in zip(axes, improvements.items()):
        axis.hist(values, bins=20)
        axis.axvline(0, linestyle="--", linewidth=1)
        axis.set_title(f"{label}: ResShift improvement")
        axis.set_xlabel("Positive = ResShift better")
        axis.set_ylabel("Number of images")
        axis.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(
        output_dir / "per-image-improvement.png",
        dpi=180,
        bbox_inches="tight",
    )
    plt.close(fig)

    # The current pipeline records ResShift wall time including model startup.
    timing_path = metrics_dir / f"resshift_timing_x{scale}.json"

    if timing_path.is_file():
        timing = json.loads(timing_path.read_text(encoding="utf-8"))

        fig, axis = plt.subplots(figsize=(6, 4))
        axis.bar(
            ["ResShift"],
            [timing["avg_wall_seconds_per_image_including_model_startup"]],
        )
        axis.set_ylabel("Seconds per image")
        axis.set_title("ResShift average wall time (including model startup)")
        axis.grid(axis="y", alpha=0.25)

        fig.tight_layout()
        fig.savefig(
            output_dir / "resshift-runtime.png",
            dpi=180,
            bbox_inches="tight",
        )
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate experiment visualizations.")
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--scale", type=int, default=4)
    parser.add_argument("--num-examples", type=int, default=12)
    args = parser.parse_args()
    root = args.project_root.resolve()

    save_comparisons(root, args.scale, args.num_examples)
    save_metric_plots(root, args.scale)

    print(f"Visualizations saved under {root / 'experiment/results/visualizations'}")


if __name__ == "__main__":
    main()
