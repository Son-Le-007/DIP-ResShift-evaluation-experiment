#!/usr/bin/env python3
"""Run the minimal BSD100 x4 experiment end-to-end."""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def run(scripts: Path, name: str, *args: str) -> None:
    command = [sys.executable, str(scripts / name), *args]
    print("\n$", " ".join(command), flush=True)
    subprocess.run(command, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="BSD100 x4: Bicubic baseline vs pretrained ResShift"
    )
    parser.add_argument("--download", action="store_true", help="Download BSD100")
    parser.add_argument("--force-download", action="store_true", help="Replace existing HR images")
    parser.add_argument("--scale", type=int, default=4)
    parser.add_argument("--chop-size", type=int, default=256)
    parser.add_argument("--chop-stride", type=int, default=224)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-examples", type=int, default=12)
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[2]
    scripts = Path(__file__).resolve().parent
    hr_dir = root / "experiment/data/HR"

    if args.download or not any(hr_dir.glob("*.png")):
        download_args = ["--project-root", str(root)]
        if args.force_download:
            download_args.append("--force")
        run(scripts, "download_bsd100.py", *download_args)

    run(scripts, "prepare_data.py", "--project-root", str(root), "--scale", str(args.scale))
    run(
        scripts,
        "run_resshift.py",
        "--project-root", str(root),
        "--scale", str(args.scale),
        "--chop-size", str(args.chop_size),
        "--chop-stride", str(args.chop_stride),
        "--batch-size", str(args.batch_size),
    )
    run(scripts, "evaluate.py", "--project-root", str(root), "--scale", str(args.scale))
    run(
        scripts,
        "visualize.py",
        "--project-root", str(root),
        "--scale", str(args.scale),
        "--num-examples", str(args.num_examples),
    )


if __name__ == "__main__":
    main()
