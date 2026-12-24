
from __future__ import annotations

import csv
import gc
import json
from pathlib import Path

import cv2
import lpips as lpips_pkg
import numpy as np
import pyiqa
import torch
from skimage.metrics import structural_similarity

from .config import MetricSpec

# Cache GPU metric models to avoid repeated initialization.
_GPU_MODELS: dict[str, object] = {}


def _cuda_device() -> torch.device:
    """Return the CUDA device or raise an error if unavailable."""
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for LPIPS, CLIPIQA, and MUSIQ.")
    return torch.device("cuda")


def _release_cuda() -> None:
    """Release unused GPU memory."""
    gc.collect()
    torch.cuda.empty_cache()


def unload_gpu_metric(name: str | None = None) -> None:
    """Unload a specific GPU metric or clear all cached models."""
    if name is None:
        _GPU_MODELS.clear()
    else:
        _GPU_MODELS.pop(name, None)
    _release_cuda()


def unload_lpips() -> None:
    """Unload the LPIPS model."""
    unload_gpu_metric("lpips")


def unload_clipiqa() -> None:
    """Unload the CLIPIQA model."""
    unload_gpu_metric("clipiqa")


def unload_musiq() -> None:
    """Unload the MUSIQ model."""
    unload_gpu_metric("musiq")


def _load_gpu_metric(name: str):
    """Load and cache a GPU metric model."""
    if name in _GPU_MODELS:
        return _GPU_MODELS[name]

    # Keep only one metric model in GPU memory at a time.
    if _GPU_MODELS:
        _GPU_MODELS.clear()
        _release_cuda()

    device = _cuda_device()
    if name == "lpips":
        model = lpips_pkg.LPIPS(net="alex").to(device).eval()
    elif name == "clipiqa":
        model = pyiqa.create_metric("clipiqa", device=device).eval()
    elif name == "musiq":
        model = pyiqa.create_metric("musiq", device=device).eval()
    else:
        raise ValueError(f"Unknown GPU metric: {name}")

    _GPU_MODELS[name] = model
    return model


def read_rgb(path: Path) -> np.ndarray:
    """Read an image and convert it from BGR to RGB."""
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError(f"Cannot read image: {path}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def _to_tensor01(rgb: np.ndarray, device: torch.device) -> torch.Tensor:
    """Convert an RGB image to a normalized PyTorch tensor."""
    return torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).to(device=device, dtype=torch.float32) / 255.0


def mse(hr: np.ndarray, sr: np.ndarray) -> float:
    """Calculate Mean Squared Error."""
    return float(np.mean((hr.astype(np.float32) - sr.astype(np.float32)) ** 2))


def psnr_db(hr: np.ndarray, sr: np.ndarray) -> float:
    """Calculate Peak Signal-to-Noise Ratio in dB."""
    err = mse(hr, sr)
    return float("inf") if err == 0 else float(10.0 * np.log10((255.0 ** 2) / err))


def ssim(hr: np.ndarray, sr: np.ndarray) -> float:
    """Calculate Structural Similarity Index."""
    return float(structural_similarity(hr, sr, channel_axis=2, data_range=255))


def lpips_metric(hr: np.ndarray, sr: np.ndarray) -> float:
    """Calculate LPIPS perceptual distance."""
    model = _load_gpu_metric("lpips")
    device = _cuda_device()
    hr_t = _to_tensor01(hr, device) * 2.0 - 1.0
    sr_t = _to_tensor01(sr, device) * 2.0 - 1.0
    with torch.no_grad():
        return float(model(hr_t, sr_t).item())


def clipiqa_metric(_hr: np.ndarray, sr: np.ndarray) -> float:
    """Calculate CLIPIQA image quality score."""
    model = _load_gpu_metric("clipiqa")
    sr_t = _to_tensor01(sr, _cuda_device())
    with torch.no_grad():
        return float(model(sr_t).item())


def musiq_metric(_hr: np.ndarray, sr: np.ndarray) -> float:
    """Calculate MUSIQ image quality score."""
    model = _load_gpu_metric("musiq")
    sr_t = _to_tensor01(sr, _cuda_device())
    with torch.no_grad():
        return float(model(sr_t).item())


# Map GPU metric functions to their model identifiers.
GPU_METRIC_FNS: dict[type | object, str] = {
    lpips_metric: "lpips",
    clipiqa_metric: "clipiqa",
    musiq_metric: "musiq",
}


def evaluate_dataset(
    hr_dir: Path,
    baseline_dir: Path,
    model_dir: Path,
    metrics_dir: Path,
    dataset_name: str,
    experiment_name: str,
    scale: int,
    metric_specs: list[MetricSpec],
    baseline_name: str = "bicubic",
    model_name: str = "resshift",
) -> Path:
    """Evaluate SR outputs and export per-image metrics and summary statistics."""
    metrics_dir.mkdir(parents=True, exist_ok=True)
    hr_paths = sorted(hr_dir.glob("*.png"))
    if not hr_paths:
        raise SystemExit(f"No HR PNG images found in {hr_dir}.")

    # Validate that both methods have outputs for every HR image.
    methods = {baseline_name: baseline_dir, model_name: model_dir}
    for method, directory in methods.items():
        missing = [p.name for p in hr_paths if not (directory / p.name).is_file()]
        if missing:
            raise SystemExit(f"{method} missing {len(missing)} outputs in {directory} (e.g. {missing[:3]}).")

    rows: list[dict[str, str | float]] = [{"image": p.name} for p in hr_paths]
    cpu_specs = [s for s in metric_specs if s.fn not in GPU_METRIC_FNS]
    gpu_specs = [s for s in metric_specs if s.fn in GPU_METRIC_FNS]

    # 1. Evaluate CPU metrics.
    if cpu_specs:
        for idx, hr_path in enumerate(hr_paths):
            hr = read_rgb(hr_path)
            for method, directory in methods.items():
                sr = read_rgb(directory / hr_path.name)
                h, w = sr.shape[:2]
                hr_crop = hr[:h, :w]
                if hr_crop.shape != sr.shape:
                    raise ValueError(f"Shape mismatch for {hr_path.name}: HR={hr_crop.shape}, {method}={sr.shape}")
                for spec in cpu_specs:
                    rows[idx][f"{method}_{spec.name}"] = spec.fn(hr_crop, sr)
        print(f"[ok] cpu metrics: {[s.name for s in cpu_specs]}", flush=True)

    # 2. Evaluate GPU metrics sequentially to limit memory usage.
    for spec in gpu_specs:
        gpu_key = GPU_METRIC_FNS[spec.fn]
        try:
            _load_gpu_metric(gpu_key)
            for idx, hr_path in enumerate(hr_paths):
                hr = read_rgb(hr_path)
                for method, directory in methods.items():
                    sr = read_rgb(directory / hr_path.name)
                    h, w = sr.shape[:2]
                    hr_crop = hr[:h, :w]
                    rows[idx][f"{method}_{spec.name}"] = spec.fn(hr_crop, sr)
            print(f"[ok] {spec.name} (gpu)", flush=True)
        finally:
            unload_gpu_metric(gpu_key)

    # Export per-image metric scores.
    fields = ["image"] + [f"{m}_{s.name}" for m in methods for s in metric_specs]
    per_image_path = metrics_dir / f"per_image_metrics_x{scale}.csv"
    with per_image_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    # Calculate mean, standard deviation, and mean difference.
    summary_metrics: dict[str, dict[str, float]] = {}
    for spec in metric_specs:
        b_vals = np.asarray([float(r[f"{baseline_name}_{spec.name}"]) for r in rows])
        m_vals = np.asarray([float(r[f"{model_name}_{spec.name}"]) for r in rows])
        summary_metrics[spec.name] = {
            f"{baseline_name}_mean": float(np.mean(b_vals)),
            f"{baseline_name}_std": float(np.std(b_vals)),
            f"{model_name}_mean": float(np.mean(m_vals)),
            f"{model_name}_std": float(np.std(m_vals)),
            f"mean_delta_{model_name}_minus_{baseline_name}": float(np.mean(m_vals - b_vals)),
        }

    # Save experiment metadata and aggregated results.
    summary = {
        "experiment": experiment_name,
        "dataset": dataset_name,
        "num_images": len(rows),
        "scale": scale,
        "protocol": "RGB metrics; no border shaving; HR cropped at bottom/right to match x4 dimensions.",
        "metrics": summary_metrics,
    }
    summary_path = metrics_dir / f"summary_x{scale}.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary_path
