from __future__ import annotations

import json
import shutil
import sys
import tarfile
import tempfile
import time
import urllib.request
from pathlib import Path

import cv2
import numpy as np

from .metrics import read_rgb


def _safe_extract(archive: tarfile.TarFile, dest: Path) -> None:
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
    ds_cfg = cfg.get("datasets", {}).get(dataset_name)
    if not ds_cfg or "download_url" not in ds_cfg:
        raise SystemExit(f"No download_url configured for dataset '{dataset_name}'.")

    existing = sorted(hr_dir.glob("*.png")) if hr_dir.exists() else []
    if existing and not force:
        print(f"[{dataset_name}] Found {len(existing)} HR images; skipping download.")
        return

    hr_dir.parent.mkdir(parents=True, exist_ok=True)
    url = ds_cfg["download_url"]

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

        images = sorted(extracted.rglob("*.png"))
        if not images:
            raise RuntimeError(f"No PNG images found in archive for {dataset_name}.")
        for img in images:
            shutil.copy2(img, staged / img.name)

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
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.clip(np.round(image * 255.0), 0, 255).astype(np.uint8)
    cv2.imwrite(str(path), cv2.cvtColor(arr, cv2.COLOR_RGB2BGR))


def preprocess_dataset(
    resshift_repo: Path,
    hr_dir: Path,
    lr_dir: Path,
    baseline_dir: Path,
    metrics_dir: Path,
    scale: int,
    degradation: str,
) -> None:
    if str(resshift_repo) not in sys.path:
        sys.path.insert(0, str(resshift_repo))
    from basicsr.utils.matlab_functions import imresize

    images = sorted(hr_dir.glob("*.png"))
    if not images:
        raise SystemExit(f"No HR images in {hr_dir}.")

    lr_dir.mkdir(parents=True, exist_ok=True)
    baseline_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)

    elapsed = 0.0
    for path in images:
        hr = read_rgb(path).astype(np.float32) / 255.0
        h = (hr.shape[0] // scale) * scale
        w = (hr.shape[1] // scale) * scale
        hr = hr[:h, :w]

        if degradation == "bicubic":
            lr = imresize(hr, 1.0 / scale, antialiasing=True)
        elif degradation == "realesrgan":
            # Keep existing LR if pre-generated for Real-ESRGAN degradation; otherwise fall back to bicubic crop.
            existing_lr = lr_dir / path.name
            lr = (read_rgb(existing_lr).astype(np.float32) / 255.0) if existing_lr.is_file() else imresize(hr, 1.0 / scale, antialiasing=True)
        else:
            raise ValueError(f"Unsupported degradation: {degradation}")

        t0 = time.perf_counter()
        bicubic = imresize(lr, scale, antialiasing=False)
        elapsed += time.perf_counter() - t0

        _save_rgb01(lr_dir / path.name, lr)
        _save_rgb01(baseline_dir / path.name, bicubic)

    timing = {
        "method": f"baseline_bicubic ({degradation})",
        "num_images": len(images),
        "scale": scale,
        "total_seconds": elapsed,
        "avg_seconds_per_image": elapsed / len(images),
    }
    (metrics_dir / f"bicubic_timing_x{scale}.json").write_text(json.dumps(timing, indent=2), encoding="utf-8")