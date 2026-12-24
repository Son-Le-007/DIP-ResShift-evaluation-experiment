
from __future__ import annotations

import argparse
import gc
import sys
from pathlib import Path

import torch

# Add the project root to the Python import path.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiment.src.config import discover_datasets, get_experiment, load_config, load_metrics
from experiment.src.data import preprocess_dataset
from experiment.src.inference import run_resshift_inference
from experiment.src.metrics import evaluate_dataset, unload_gpu_metric
from experiment.src.visualize import save_comparisons, save_metric_plots

# Available pipeline stages.
ALL_STAGES = ("preprocess", "inference", "evaluate", "visualize")


def _positive_int(value: str) -> int:
    """Validate that a CLI argument is a positive integer."""
    try:
        number = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError("Must be an integer.")

    if number <= 0:
        raise argparse.ArgumentTypeError("Must be a positive integer.")

    return number


def _release_gpu() -> None:
    """Release unused Python and CUDA memory."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def main() -> None:
    """Run the configured super-resolution experiment pipeline."""
    parser = argparse.ArgumentParser(description="Unified SR experiment runner.")
    parser.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument(
        "--experiment",
        nargs="+",
        default=None,
        help="One or more experiment IDs. Defaults to all configured experiments.",
    )
    parser.add_argument("--datasets", nargs="+", default=None)
    parser.add_argument(
        "--stages",
        nargs="+",
        choices=ALL_STAGES,
        default=list(ALL_STAGES),
    )
    parser.add_argument("--num-examples", type=int, default=12)

    # Optional ResShift inference overrides.
    parser.add_argument(
        "--chop-size",
        type=int,
        choices=[64, 256, 512],
        default=None,
        help="Override ResShift chop size.",
    )
    parser.add_argument(
        "--chop-stride",
        type=_positive_int,
        default=None,
        help="Override ResShift chop stride.",
    )
    parser.add_argument(
        "--batch-size",
        type=_positive_int,
        default=None,
        help="Override ResShift batch size.",
    )

    args = parser.parse_args()

    # Resolve project paths and load configuration.
    root = args.project_root.resolve()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

    cfg = load_config(root, args.config)

    # Select all configured experiments if none are specified.
    experiment_names = args.experiment or list(cfg["experiments"].keys())

    # Validate requested experiment IDs.
    unknown_experiments = [
        name for name in experiment_names if name not in cfg["experiments"]
    ]
    if unknown_experiments:
        raise SystemExit(
            f"Unknown experiment(s): {', '.join(unknown_experiments)}. "
            f"Available experiments: {', '.join(cfg['experiments'].keys())}"
        )

    experiments = [
        get_experiment(cfg, name) for name in experiment_names
    ]

    # Load metric functions and resolve data directories.
    metric_specs = load_metrics(cfg)

    datasets_root = root / cfg["datasets_root"]
    results_root = root / cfg["results_root"]
    resshift_repo = root / cfg["resshift_repo"]

    datasets = discover_datasets(datasets_root, args.datasets)

    if not datasets:
        raise SystemExit(
            f"No datasets found under {datasets_root}/*/HR/*.png. "
            "Please provide datasets in the expected directory structure."
        )

    # Execute selected stages for each experiment and dataset.
    for exp in experiments:
        print(f"\n{'=' * 60}")
        print(f"Experiment: {exp.name}")
        print(f"{'=' * 60}")

        for ds in datasets:
            print(f"\nProcessing dataset: {ds}")

            # Define input and output directories.
            hr_dir = datasets_root / ds / "HR"
            lr_dir = datasets_root / ds / "LR"
            ds_results = results_root / exp.name / ds
            sr_root = ds_results / "SR"
            baseline_dir = sr_root / f"Bicubic_x{exp.scale}"
            model_dir = sr_root / f"ResShift_x{exp.scale}"
            metrics_dir = ds_results / "metrics"
            vis_dir = ds_results / "visualizations"

            # Prepare LR images and Bicubic baseline.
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

            # Run ResShift inference.
            if "inference" in args.stages:
                run_resshift_inference(
                    resshift_repo,
                    lr_dir,
                    model_dir,
                    metrics_dir,
                    exp.scale,
                    exp.model,
                    seed=exp.seed,
                    chop_size=args.chop_size,
                    chop_stride=args.chop_stride,
                    batch_size=args.batch_size,
                )
                _release_gpu()

            # Evaluate Bicubic and ResShift outputs.
            if "evaluate" in args.stages:
                try:
                    evaluate_dataset(
                        hr_dir,
                        baseline_dir,
                        model_dir,
                        metrics_dir,
                        ds,
                        exp.name,
                        exp.scale,
                        metric_specs,
                    )
                finally:
                    unload_gpu_metric()

            # Save visual comparisons and metric plots.
            if "visualize" in args.stages:
                save_comparisons(
                    hr_dir,
                    lr_dir,
                    baseline_dir,
                    model_dir,
                    vis_dir,
                    exp.scale,
                    args.num_examples,
                )
                save_metric_plots(metrics_dir, vis_dir, exp.scale, metric_specs)


if __name__ == "__main__":
    main()
