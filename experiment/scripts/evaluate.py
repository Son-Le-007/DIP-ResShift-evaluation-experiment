
#!/usr/bin/env python3
"""Evaluate Bicubic and ResShift x4 outputs against BSD100 HR images."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
from skimage.metrics import structural_similarity


METRICS = ("mse", "psnr_db", "ssim")


def read_rgb(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError(f"Cannot read image: {path}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def full_reference_metrics(hr: np.ndarray, sr: np.ndarray) -> dict[str, float]:
    if hr.shape != sr.shape:
        raise ValueError(f"Shape mismatch: HR={hr.shape}, SR={sr.shape}")

    hr_f = hr.astype(np.float32)
    sr_f = sr.astype(np.float32)

    mse = float(np.mean((hr_f - sr_f) ** 2))
    psnr = float("inf") if mse == 0 else float(10 * np.log10(255.0**2 / mse))
    ssim = float(structural_similarity(hr, sr, channel_axis=2, data_range=255))

    return {"mse": mse, "psnr_db": psnr, "ssim": ssim}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compute MSE, PSNR and SSIM for BSD100 x4."
    )
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--scale", type=int, default=4)
    args = parser.parse_args()
    root = args.project_root.resolve()

    hr_dir = root / "experiment/data/HR"
    output_dirs = {
        "bicubic": root / f"experiment/results/SR/Bicubic_x{args.scale}",
        "resshift": root / f"experiment/results/SR/ResShift_x{args.scale}",
    }
    output_dir = root / "experiment/results/metrics"
    output_dir.mkdir(parents=True, exist_ok=True)

    hr_paths = sorted(hr_dir.glob("*.png"))
    if not hr_paths:
        raise SystemExit(f"No HR PNG images found in {hr_dir}.")

    for method, directory in output_dirs.items():
        missing = [p.name for p in hr_paths if not (directory / p.name).is_file()]
        if missing:
            raise SystemExit(
                f"{method} outputs missing {len(missing)} image(s), "
                f"e.g. {missing[:3]} in {directory}"
            )

    rows: list[dict[str, str | float]] = []

    print("Computing MSE, PSNR and SSIM...", flush=True)

    for index, hr_path in enumerate(hr_paths, start=1):
        name = hr_path.name
        hr = read_rgb(hr_path)
        row: dict[str, str | float] = {"image": name}

        for method, directory in output_dirs.items():
            sr = read_rgb(directory / name)

            # Match the bottom/right crop used when preparing the x4 LR images.
            h, w = sr.shape[:2]
            hr_crop = hr[:h, :w]
            if hr_crop.shape != sr.shape:
                raise ValueError(
                    f"Unexpected dimensions for {name}: "
                    f"HR crop={hr_crop.shape}, {method}={sr.shape}"
                )

            scores = full_reference_metrics(hr_crop, sr)
            for metric, value in scores.items():
                row[f"{method}_{metric}"] = value

        rows.append(row)
        print(f"[{index}/{len(hr_paths)}] Evaluated {name}", flush=True)

    fields = ["image"] + [
        f"{method}_{metric}"
        for method in ("bicubic", "resshift")
        for metric in METRICS
    ]

    per_image_path = output_dir / f"per_image_metrics_x{args.scale}.csv"
    with per_image_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    summary: dict[str, object] = {
        "dataset": "BSD100",
        "num_images": len(rows),
        "scale": args.scale,
        "protocol": (
            "RGB metrics; no border shaving; HR cropped at bottom/right "
            "to match x4 dimensions. MSE, PSNR and SSIM use HR references."
        ),
        "metrics": {},
    }

    summary_metrics = summary["metrics"]
    assert isinstance(summary_metrics, dict)

    for metric in METRICS:
        bicubic_values = np.asarray(
            [float(row[f"bicubic_{metric}"]) for row in rows]
        )
        resshift_values = np.asarray(
            [float(row[f"resshift_{metric}"]) for row in rows]
        )

        summary_metrics[metric] = {
            "direction": "lower" if metric == "mse" else "higher",
            "bicubic_mean": float(np.mean(bicubic_values)),
            "bicubic_std": float(np.std(bicubic_values)),
            "resshift_mean": float(np.mean(resshift_values)),
            "resshift_std": float(np.std(resshift_values)),
            "mean_delta_resshift_minus_bicubic": float(
                np.mean(resshift_values - bicubic_values)
            ),
        }

    summary_path = output_dir / f"summary_x{args.scale}.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    with (output_dir / f"summary_x{args.scale}.csv").open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.writer(file)
        writer.writerow([
            "metric", "bicubic_mean", "bicubic_std",
            "resshift_mean", "resshift_std", "direction"
        ])

        for metric, values in summary_metrics.items():
            writer.writerow([
                metric,
                values["bicubic_mean"],
                values["bicubic_std"],
                values["resshift_mean"],
                values["resshift_std"],
                values["direction"],
            ])

    print(f"\nPer-image metrics: {per_image_path}")
    print(f"Summary: {summary_path}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
