#!/usr/bin/env python3
"""Download BSD100 HR images into experiment/data/HR."""
from __future__ import annotations

import argparse
import shutil
import tarfile
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

URL = "https://huggingface.co/datasets/eugenesiow/BSD100/resolve/main/data/BSD100_HR.tar.gz"


def download_with_retry(url: str, dest: Path, retries: int = 3, timeout: float = 30.0) -> None:
    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        tmp_part = dest.with_suffix(dest.suffix + ".part")
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "bsd100-downloader/1.0"})
            with urllib.request.urlopen(req, timeout=timeout) as resp, tmp_part.open("wb") as out:
                total = resp.headers.get("Content-Length")
                total_bytes = int(total) if total and total.isdigit() else None
                downloaded = 0
                last_log = 0.0

                while True:
                    chunk = resp.read(256 * 1024)
                    if not chunk:
                        break
                    out.write(chunk)
                    downloaded += len(chunk)
                    now = time.monotonic()
                    if now - last_log >= 2.0:
                        if total_bytes:
                            pct = downloaded * 100.0 / total_bytes
                            print(f"  {downloaded / (1024 * 1024):.1f}/{total_bytes / (1024 * 1024):.1f} MB ({pct:.0f}%)")
                        else:
                            print(f"  {downloaded / (1024 * 1024):.1f} MB")
                        last_log = now

            if downloaded == 0:
                raise RuntimeError("Downloaded archive is empty.")
            tmp_part.replace(dest)
            return
        except (urllib.error.URLError, TimeoutError, OSError, RuntimeError) as exc:
            last_err = exc
            if tmp_part.exists():
                tmp_part.unlink(missing_ok=True)
            if attempt < retries:
                wait = 2 ** attempt
                print(f"Download attempt {attempt}/{retries} failed ({exc}); retrying in {wait}s...")
                time.sleep(wait)

    raise RuntimeError(f"Failed to download {url} after {retries} attempts: {last_err}")


def safe_extract(archive: tarfile.TarFile, dest: Path) -> None:
    root = dest.resolve()
    for member in archive.getmembers():
        if member.issym() or member.islnk():
            raise RuntimeError(f"Refusing link member in archive: {member.name}")
        target = (dest / member.name).resolve()
        if target != root and root not in target.parents:
            raise RuntimeError(f"Unsafe archive path: {member.name}")
    try:
        archive.extractall(dest, filter="data")
    except TypeError:
        archive.extractall(dest)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--timeout", type=float, default=30.0)
    args = parser.parse_args()

    project_root = args.project_root.resolve()
    output = project_root / "experiment/data/HR"
    existing = sorted(output.glob("*.png")) if output.exists() else []
    if existing and not args.force:
        print(f"Found {len(existing)} images in {output}; skipping download.")
        return

    output.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as temp_dir:
        tmp_root = Path(temp_dir)
        archive_path = tmp_root / "BSD100_HR.tar.gz"
        extracted = tmp_root / "extracted"
        staged = tmp_root / "HR_staged"
        extracted.mkdir()
        staged.mkdir()

        print(f"Downloading BSD100 from {URL}")
        download_with_retry(URL, archive_path, retries=3, timeout=args.timeout)

        with tarfile.open(archive_path, "r:gz") as archive:
            safe_extract(archive, extracted)

        images = sorted(extracted.rglob("*.png"))
        if not images:
            raise RuntimeError("No PNG images found in BSD100 archive.")

        seen_names: set[str] = set()
        for image in images:
            if image.name in seen_names:
                raise RuntimeError(f"Duplicate PNG filename in archive: {image.name}")
            seen_names.add(image.name)
            shutil.copy2(image, staged / image.name)

        # Swap only after staging is completely populated and verified.
        backup = output.parent / f".HR_backup_{time.time_ns()}"
        had_existing = output.exists()
        if had_existing:
            output.rename(backup)
        try:
            shutil.move(str(staged), str(output))
        except Exception:
            if backup.exists() and not output.exists():
                backup.rename(output)
            raise
        finally:
            if backup.exists():
                shutil.rmtree(backup, ignore_errors=True)

    final_count = len(list(output.glob("*.png")))
    print(f"Downloaded {final_count} images to {output}")
    if final_count != 100:
        print(f"Warning: expected 100 BSD100 images, found {final_count}.")


if __name__ == "__main__":
    main()