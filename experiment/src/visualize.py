
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np

from .config import MetricSpec
from .metrics import read_rgb

TABLE_COLUMNS = (
    ("psnr_db", "PSNR"),
    ("ssim", "SSIM"),
    ("lpips", "LPIPS"),
    ("clipiqa", "CLIPIQA"),
    ("musiq", "MUSIQ"),
)


def _best_crop_box(hr: np.ndarray, crop_ratio: float = 0.25) -> tuple[int, int, int, int]:
    """Find a crop region with high image detail."""
    h, w = hr.shape[:2]
    ch = max(16, int(round(h * crop_ratio)))
    cw = max(16, int(round(w * crop_ratio)))
    gray = hr.astype(np.float32).mean(axis=2)

    gy, gx = np.gradient(gray)
    energy = gy * gy + gx * gx
    integral = energy.cumsum(axis=0).cumsum(axis=1)

    best_score = -1.0
    best_box = (0, 0, cw, ch)
    step_y = max(1, ch // 4)
    step_x = max(1, cw // 4)

    for y0 in range(0, max(1, h - ch + 1), step_y):
        y1 = min(h, y0 + ch)
        for x0 in range(0, max(1, w - cw + 1), step_x):
            x1 = min(w, x0 + cw)
            total = integral[y1 - 1, x1 - 1]
            if y0 > 0:
                total -= integral[y0 - 1, x1 - 1]
            if x0 > 0:
                total -= integral[y1 - 1, x0 - 1]
            if y0 > 0 and x0 > 0:
                total += integral[y0 - 1, x0 - 1]
            score = float(total) / max(1, (y1 - y0) * (x1 - x0))
            if score > best_score:
                best_score = score
                best_box = (x0, y0, x1 - x0, y1 - y0)
    return best_box


def save_comparisons(
    hr_dir: Path,
    lr_dir: Path,
    baseline_dir: Path,
    model_dir: Path,
    vis_dir: Path,
    scale: int,
    num_examples: int,
) -> None:
    """Save side-by-side SR comparisons with highlighted detail crops."""
    out_dir = vis_dir / "side-by-side-comparison"
    out_dir.mkdir(parents=True, exist_ok=True)

    paths = sorted(hr_dir.glob("*.png"))[:num_examples]
    if not paths:
        raise SystemExit(f"No HR PNG images found in {hr_dir}.")

    for path in paths:
        name = path.name
        hr = read_rgb(hr_dir / name)
        lr = read_rgb(lr_dir / name)
        bicubic = read_rgb(baseline_dir / name)
        resshift = read_rgb(model_dir / name)

        panels = [
            ("HR", hr),
            (f"LR (x{scale})", lr),
            ("Bicubic SR", bicubic),
            ("ResShift SR", resshift),
        ]

        x0, y0, cw, ch = _best_crop_box(hr)
        lr_x0, lr_y0 = x0 // scale, y0 // scale
        lr_cw, lr_ch = max(1, cw // scale), max(1, ch // scale)

        fig, axes = plt.subplots(2, 4, figsize=(16, 7.5), gridspec_kw={"height_ratios": [2.2, 1.0]})

        hr_h, hr_w = hr.shape[:2]
        lr_h, lr_w = lr.shape[:2]

        for col, (title, img) in enumerate(panels):
            ax_full = axes[0, col]

            if col == 1:
                # Display LR at 1/scale of HR.
                left = (hr_w - lr_w) / 2
                top = (hr_h - lr_h) / 2

                ax_full.imshow(
                    img,
                    extent=(left, left + lr_w, top + lr_h, top),
                )

                bx = left + lr_x0
                by = top + lr_y0
                bw, bh = lr_cw, lr_ch

                crop = img[
                    lr_y0 : lr_y0 + lr_ch,
                    lr_x0 : lr_x0 + lr_cw,
                ]
            else:
                ax_full.imshow(img)
                bx, by, bw, bh = x0, y0, cw, ch

                crop = img[y0 : y0 + ch, x0 : x0 + cw]

            ax_full.set_xlim(0, hr_w)
            ax_full.set_ylim(hr_h, 0)
            ax_full.set_title(title)
            ax_full.axis("off")

            ax_full.add_patch(
                Rectangle(
                    (bx, by),
                    bw,
                    bh,
                    fill=False,
                    edgecolor="#ff3b30",
                    linewidth=1.8,
                )
            )

            # Display the corresponding detail crop.
            ax_crop = axes[1, col]
            ax_crop.imshow(crop)
            ax_crop.set_xticks([])
            ax_crop.set_yticks([])

            for spine in ax_crop.spines.values():
                spine.set_edgecolor("#ff3b30")
                spine.set_linewidth(1.5)

        fig.suptitle(path.stem)
        fig.tight_layout()
        fig.savefig(
            out_dir / f"{path.stem}_comparison.png",
            dpi=160,
            bbox_inches="tight",
        )
        plt.close(fig)


def _load_runtime(metrics_dir: Path, scale: int, prefix: str, keys: tuple[str, ...]) -> float | None:
    """Load runtime information from the corresponding JSON file."""
    path = metrics_dir / f"{prefix}_timing_x{scale}.json"
    if not path.is_file():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    for k in keys:
        if k in data:
            return float(data[k])
    return None


def _fmt_metric(metric_entry: dict | None, method: str, key: str) -> str:
    """Format metric mean and standard deviation for display."""
    if not metric_entry:
        return "-"
    mean = metric_entry.get(f"{method}_mean")
    if mean is None:
        return "-"
    std = metric_entry.get(f"{method}_std")
    if key == "psnr_db":
        return f"{mean:.2f}" if std is None else f"{mean:.2f}±{std:.2f}"
    if key == "musiq":
        return f"{mean:.2f}" if std is None else f"{mean:.2f}±{std:.2f}"
    return f"{mean:.4f}" if std is None else f"{mean:.4f}±{std:.4f}"


def _table_title(summary: dict, scale: int) -> str:
    """Generate the metric comparison table title."""
    exp_name = summary.get("experiment", "")

    degradation_labels = {
        "bicubic_x4": "Bicubic Downsampling",
        "realesrgan_x4": "Real-ESRGAN Degradation",
    }

    degradation = degradation_labels.get(
        exp_name,
        f"{exp_name.replace('_', ' ').title()} Degradation",
    )

    return (
        f"{degradation} (×{scale}) | "
        f"ResShift vs. Bicubic Interpolation | Mean ± Std"
    )


def _metric_header(metrics_data: dict, key: str, label: str) -> str:
    """Add an arrow indicating the mean difference between two methods."""
    entry = metrics_data.get(key)
    if not entry:
        return label

    baseline = entry.get("bicubic_mean")
    resshift = entry.get("resshift_mean")

    # Skip annotation when either mean is unavailable.
    if baseline is None or resshift is None:
        return label

    # Determine arrow direction from the mean comparison.
    if baseline > resshift:
        arrow = "↓"
    elif baseline < resshift:
        arrow = "↑"
    else:
        arrow = "↔"

    return f"{label}{arrow}"


def save_metric_plots(metrics_dir: Path, vis_dir: Path, scale: int, metric_specs: list[MetricSpec]) -> None:
    """Generate and save metric comparison tables and visualizations."""
    summary_path = metrics_dir / f"summary_x{scale}.json"
    if not summary_path.is_file():
        raise SystemExit(f"Summary JSON not found: {summary_path}. Run evaluate first.")

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    metrics_data = summary.get("metrics", {})
    num_images = max(1, int(summary.get("num_images") or 1))

    bicubic_rt = _load_runtime(metrics_dir, scale, "bicubic", ("avg_seconds_per_image", "total_seconds"))
    resshift_rt = _load_runtime(
        metrics_dir,
        scale,
        "resshift",
        (
            "avg_wall_seconds_per_image_including_model_startup",
            "avg_seconds_per_image",
            "total_wall_seconds_including_model_startup",
            "total_seconds",
        ),
    )
    if bicubic_rt is not None and "bicubic_timing_x" in str(metrics_dir):
        pass
    bicubic_data = (
        json.loads((metrics_dir / f"bicubic_timing_x{scale}.json").read_text(encoding="utf-8"))
        if (metrics_dir / f"bicubic_timing_x{scale}.json").is_file()
        else {}
    )
    resshift_data = (
        json.loads((metrics_dir / f"resshift_timing_x{scale}.json").read_text(encoding="utf-8"))
        if (metrics_dir / f"resshift_timing_x{scale}.json").is_file()
        else {}
    )
    if "avg_seconds_per_image" not in bicubic_data and bicubic_rt is not None:
        bicubic_rt = bicubic_rt / num_images
    if (
        "avg_wall_seconds_per_image_including_model_startup" not in resshift_data
        and "avg_seconds_per_image" not in resshift_data
        and resshift_rt is not None
    ):
        resshift_rt = resshift_rt / num_images

    headers = [
        "Method",
        *(_metric_header(metrics_data, key, label) for key, label in TABLE_COLUMNS),
        "Runtime (s/img)",
    ]
    rows = [
        [
            "Bicubic",
            *(_fmt_metric(metrics_data.get(k), "bicubic", k) for k, _ in TABLE_COLUMNS),
            "-" if bicubic_rt is None else f"{bicubic_rt:.2f}",
        ],
        [
            "ResShift",
            *(_fmt_metric(metrics_data.get(k), "resshift", k) for k, _ in TABLE_COLUMNS),
            "-" if resshift_rt is None else f"{resshift_rt:.2f}",
        ],
    ]

    out_dir = vis_dir / "metric-plots"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Export comparison tables in CSV and Markdown formats.
    with (out_dir / "summary_table.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(headers)
        writer.writerows(rows)

    md_lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
        *("| " + " | ".join(r) + " |" for r in rows),
    ]
    (out_dir / "summary_table.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    # Render the comparison table as an image.
    fig, ax = plt.subplots(figsize=(10.5, 2.2))
    ax.axis("off")
    plot_headers = [
        *headers[:-1],
        "Runtime\n(s/img)",
    ]

    table = ax.table(
        cellText=rows,
        colLabels=plot_headers,
        loc="center",
        cellLoc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.0, 1.8)

    for (r, c), cell in table.get_celld().items():
        cell.set_edgecolor("#333333")
        cell.set_linewidth(0.8)
        if r == 0:
            cell.set_facecolor("#eceff4")
            cell.set_text_props(weight="bold")
        elif c == 0:
            cell.set_text_props(weight="bold")

    ax.set_title(_table_title(summary, scale), fontsize=11, pad=10)
    fig.savefig(out_dir / "summary_table.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
