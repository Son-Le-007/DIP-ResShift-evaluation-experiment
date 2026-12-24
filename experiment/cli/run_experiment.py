from __future__ import annotations

import argparse
import gc
import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiment.src.config import discover_datasets, get_experiment, load_config, load_metrics
from experiment.src.data import download_dataset, preprocess_dataset
from experiment.src.inference import run_resshift_inference
from experiment.src.metrics import evaluate_dataset, unload_gpu_metric
from experiment.src.visualize import save_comparisons, save_metric_plots

ALL_STAGES = ("preprocess", "inference", "evaluate", "visualize")


def _release_gpu() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def main() -> None:
    parser = argparse.ArgumentParser(description="Unified SR experiment runner.")
    parser.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--experiment", default=None)
    parser.add_argument("--datasets", nargs="+", default=None)
    parser.add_argument("--stages", nargs="+", choices=ALL_STAGES, default=list(ALL_STAGES))
    parser.add_argument("--download", action="store_true", help="Explicitly download configured datasets.")
    parser.add_argument("--force-download", action="store_true")
    parser.add_argument("--num-examples", type=int, default=12)
    args = parser.parse_args()

    root = args.project_root.resolve()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

    cfg = load_config(root, args.config)
    exp = get_experiment(cfg, args.experiment or cfg["default_experiment"])
    metric_specs = load_metrics(cfg)

    datasets_root = root / cfg["datasets_root"]
    results_root = root / cfg["results_root"]
    resshift_repo = root / cfg["resshift_repo"]

    datasets = discover_datasets(datasets_root, args.datasets)
    if args.download:
        targets = args.datasets or list(cfg.get("datasets", {}).keys())
        for ds in targets:
            download_dataset(ds, datasets_root / ds / "HR", cfg, force=args.force_download)
        datasets = discover_datasets(datasets_root, args.datasets)

    if not datasets:
        raise SystemExit(f"No datasets found under {datasets_root}/*/HR. Pass --download if configured.")

    for ds in datasets:
        hr_dir = datasets_root / ds / "HR"
        lr_dir = datasets_root / ds / "LR"
        ds_results = results_root / exp.name / ds
        sr_root = ds_results / "SR"
        baseline_dir = sr_root / f"Bicubic_x{exp.scale}"
        model_dir = sr_root / f"ResShift_x{exp.scale}"
        metrics_dir = ds_results / "metrics"
        vis_dir = ds_results / "visualizations"

        if "preprocess" in args.stages:
            preprocess_dataset(
                resshift_repo,
                hr_dir,
                lr_dir,
                baseline_dir,
                metrics_dir,
                exp.scale,
                exp.degradation,
                degradation_params=exp.degradation_params,
                seed=exp.seed,
            )
        if "inference" in args.stages:
            run_resshift_inference(
                resshift_repo, lr_dir, model_dir, metrics_dir, exp.scale, exp.model, seed=exp.seed
            )
            _release_gpu()
        if "evaluate" in args.stages:
            try:
                evaluate_dataset(
                    hr_dir, baseline_dir, model_dir, metrics_dir, ds, exp.name, exp.scale, metric_specs
                )
            finally:
                unload_gpu_metric()              
        if "visualize" in args.stages:
            save_comparisons(hr_dir, lr_dir, baseline_dir, model_dir, vis_dir, exp.scale, args.num_examples)
            save_metric_plots(metrics_dir, vis_dir, exp.scale, metric_specs)


if __name__ == "__main__":
    main()