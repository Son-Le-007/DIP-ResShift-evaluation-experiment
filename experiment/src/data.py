
from __future__ import annotations

import json
import shutil
import sys
import tarfile
import tempfile
import time
import urllib.request
from pathlib import Path
import torch
import torch.nn.functional as F

import cv2
import numpy as np

from .metrics import read_rgb


def _safe_extract(archive: tarfile.TarFile, dest: Path) -> None:
    """Extract an archive after validating its contents."""
    root = dest.resolve()
    for member in archive.getmembers():
        if member.issym() or member.islnk():
            raise RuntimeError(f"Refusing link member: {member.name}")
        target = (dest / member.name).resolve()
        if target != root and root not in target.parents:
            raise RuntimeError(f"Unsafe path in archive: {member.name}")
    try:
        archive.extractall(dest, filter="data")
    except TypeError:
        archive.extractall(dest)


def download_dataset(dataset_name: str, hr_dir: Path, cfg: dict, force: bool = False) -> None:
    """Download and extract the configured HR dataset."""
    ds_cfg = cfg.get("datasets", {}).get(dataset_name)
    if not ds_cfg or "download_url" not in ds_cfg:
        raise SystemExit(f"No download_url configured for dataset '{dataset_name}'.")

    # Skip download when HR images already exist.
    existing = sorted(hr_dir.glob("*.png")) if hr_dir.exists() else []
    if existing and not force:
        print(f"[{dataset_name}] Found {len(existing)} HR images; skipping download.")
        return

    hr_dir.parent.mkdir(parents=True, exist_ok=True)
    url = ds_cfg["download_url"]

    # Download and extract files in a temporary directory.
    with tempfile.TemporaryDirectory() as tmp:
        tmp_root = Path(tmp)
        archive_path = tmp_root / "archive.tar.gz"
        extracted = tmp_root / "extracted"
        staged = tmp_root / "HR_staged"
        extracted.mkdir()
        staged.mkdir()

        req = urllib.request.Request(url, headers={"User-Agent": "experiment-downloader/1.0"})
        with urllib.request.urlopen(req, timeout=30.0) as resp, archive_path.open("wb") as out:
            shutil.copyfileobj(resp, out)

        with tarfile.open(archive_path, "r:gz") as tar:
            _safe_extract(tar, extracted)

        # Collect PNG images into the staging directory.
        images = sorted(extracted.rglob("*.png"))
        if not images:
            raise RuntimeError(f"No PNG images found in archive for {dataset_name}.")
        for img in images:
            shutil.copy2(img, staged / img.name)

        # Replace existing data with rollback on failure.
        backup = hr_dir.parent / f".HR_backup_{time.time_ns()}"
        if hr_dir.exists():
            hr_dir.rename(backup)
        try:
            shutil.move(str(staged), str(hr_dir))
        except Exception:
            if backup.exists() and not hr_dir.exists():
                backup.rename(hr_dir)
            raise
        finally:
            if backup.exists():
                shutil.rmtree(backup, ignore_errors=True)

    print(f"[{dataset_name}] Downloaded {len(list(hr_dir.glob('*.png')))} HR images to {hr_dir}.")


def _save_rgb01(path: Path, image: np.ndarray) -> None:
    """Save a normalized RGB image as an 8-bit PNG."""
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.clip(np.round(image * 255.0), 0, 255).astype(np.uint8)
    cv2.imwrite(str(path), cv2.cvtColor(arr, cv2.COLOR_RGB2BGR))


def _gaussian_kernel(size: int, sigma_x: float, sigma_y: float, theta: float) -> np.ndarray:
    """Generate a rotated anisotropic Gaussian blur kernel."""
    ax = np.arange(size, dtype=np.float32) - size // 2
    xx, yy = np.meshgrid(ax, ax)
    cos_t, sin_t = np.cos(theta), np.sin(theta)
    x = cos_t * xx + sin_t * yy
    y = -sin_t * xx + cos_t * yy
    kernel = np.exp(-(x**2 / (2 * sigma_x**2) + y**2 / (2 * sigma_y**2)))
    return (kernel / kernel.sum()).astype(np.float32)


def _jpeg_compress(image: np.ndarray, quality: int) -> np.ndarray:
    """Apply JPEG compression and return the decoded RGB image."""
    image_u8 = np.clip(image * 255.0, 0, 255).round().astype(np.uint8)
    bgr = cv2.cvtColor(image_u8, cv2.COLOR_RGB2BGR)
    ok, encoded = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError("JPEG encoding failed.")
    decoded = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    return cv2.cvtColor(decoded, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0


def generate_realesrgan_lr(
    hr: np.ndarray,
    scale: int,
    params: dict,
    rng: np.random.Generator,
) -> np.ndarray:
    """Generate LR images using a Real-ESRGAN-style degradation pipeline."""
    h, w = hr.shape[:2]
    if h % scale or w % scale:
        raise ValueError("HR dimensions must be divisible by scale.")

    # Apply isotropic or anisotropic Gaussian blur.
    blur = params["blur"]
    size = blur["kernel_size"]
    if rng.random() < blur["isotropic_prob"]:
        sigma = rng.uniform(*blur["sigma_range"])
        sigma_x = sigma_y = sigma
        theta = 0.0
    else:
        sigma_x = rng.uniform(*blur["sigma_range"])
        sigma_y = rng.uniform(*blur["sigma_range"])
        theta = rng.uniform(0.0, np.pi)

    kernel = _gaussian_kernel(size, sigma_x, sigma_y, theta)
    image = cv2.filter2D(hr, -1, kernel, borderType=cv2.BORDER_REFLECT_101)

    # Downsample using the configured interpolation mode.
    mode = rng.choice(params["downsample"]["modes"])
    tensor = torch.from_numpy(image).permute(2, 0, 1).unsqueeze(0)
    kwargs = {"size": (h // scale, w // scale), "mode": mode}
    if mode in ("bilinear", "bicubic"):
        kwargs["align_corners"] = False
    image = F.interpolate(tensor, **kwargs).squeeze(0).permute(1, 2, 0).numpy()
    image = np.clip(image, 0.0, 1.0)

    # Add Gaussian or Poisson noise.
    noise = params["noise"]
    if rng.random() < noise["gaussian_prob"]:
        sigma = rng.uniform(*noise["gaussian_sigma_range"]) / 255.0
        image += rng.normal(0.0, sigma, image.shape).astype(np.float32)
    else:
        scale_factor = rng.uniform(*noise["poisson_scale_range"])
        unique_values = 2 ** np.ceil(np.log2(len(np.unique(image))))
        image = image + (rng.poisson(image * unique_values) / unique_values - image) * scale_factor

    # Clip pixel values and apply JPEG compression.
    image = np.clip(image, 0.0, 1.0).astype(np.float32)
    quality = int(rng.integers(params["jpeg"]["quality_range"][0], params["jpeg"]["quality_range"][1] + 1))
    return _jpeg_compress(image, quality)


def preprocess_dataset(
    resshift_repo: Path,
    hr_dir: Path,
    lr_dir: Path,
    baseline_dir: Path,
    metrics_dir: Path,
    scale: int,
    degradation: str,
    degradation_params: dict | None = None,
    seed: int = 42,
) -> None:
    """Generate LR and Bicubic SR images and record preprocessing time."""
    if str(resshift_repo) not in sys.path:
        sys.path.insert(0, str(resshift_repo))
    from basicsr.utils.matlab_functions import imresize

    images = sorted(hr_dir.glob("*.png"))
    if not images:
        raise SystemExit(f"No HR images in {hr_dir}.")

    # Prepare output directories.
    lr_dir.mkdir(parents=True, exist_ok=True)
    baseline_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)
    elapsed = 0.0
    for path in images:
        hr = read_rgb(path).astype(np.float32) / 255.0
        h = (hr.shape[0] // scale) * scale
        w = (hr.shape[1] // scale) * scale
        hr = hr[:h, :w]

        # Generate LR images using the selected degradation method.
        if degradation == "bicubic":
            lr = imresize(hr, 1.0 / scale, antialiasing=True)
        elif degradation == "realesrgan":
            if not degradation_params:
                raise ValueError("degradation_params is required for realesrgan degradation.")
            lr = generate_realesrgan_lr(hr, scale, degradation_params, rng)
        else:
            raise ValueError(f"Unsupported degradation: {degradation}")

        # Upsample LR images to create the Bicubic baseline.
        t0 = time.perf_counter()
        bicubic = imresize(lr, scale, antialiasing=False)
        elapsed += time.perf_counter() - t0

        _save_rgb01(lr_dir / path.name, lr)
        _save_rgb01(baseline_dir / path.name, bicubic)

    # Save preprocessing runtime statistics.
    timing = {
        "method": f"baseline_bicubic ({degradation})",
        "num_images": len(images),
        "scale": scale,
        "seed": seed,
        "total_seconds": elapsed,
        "avg_seconds_per_image": elapsed / len(images),
    }
    (metrics_dir / f"bicubic_timing_x{scale}.json").write_text(json.dumps(timing, indent=2), encoding="utf-8")
