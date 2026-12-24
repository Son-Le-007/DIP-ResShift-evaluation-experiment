# SISR experiment pipeline

## Layout
- `configs/experiment_config.json`: experiment, dataset, and metric definitions.
- `data/<dataset>/HR/`: manually placed or downloaded HR images.
- `data/<dataset>/LR/`: generated LR inputs.
- `results/<experiment>/<dataset>/`: `SR/`, `metrics/`, and `visualizations/`.
- `cli/`: CLI entrypoints (`run_experiment.py`).
- `src/`: reusable implementation (`config.py`, `data.py`, `inference.py`, `metrics.py`, `visualize.py`).

## Requirements
Use the existing project environment with OpenCV, NumPy, scikit-image, Matplotlib,
PyTorch and the official `external/ResShift` checkout. Bicubic MATLAB-compatible
degradation imports `basicsr.utils.matlab_functions.imresize` from that checkout;
Real-ESRGAN degradation uses configurable blur, downsampling, noise, and JPEG
parameters with a fixed seed.

Sync dependencies with `uv`:

```bash
uv sync
```

## Run
From the repository root:

```bash
uv run python experiment/cli/run_experiment.py --experiment bicubic_x4 --datasets BSD100
uv run python experiment/cli/run_experiment.py --experiment realesrgan_x4 --datasets BSD100
```

Download BSD100 only when explicitly requested:

```bash
uv run python experiment/cli/run_experiment.py --experiment bicubic_x4 --datasets BSD100 --download
```

Run selected stages:

```bash
uv run python experiment/cli/run_experiment.py --experiment bicubic_x4 --datasets BSD100 --stages preprocess inference
uv run python experiment/cli/run_experiment.py --experiment realesrgan_x4 --datasets BSD100 --stages preprocess inference
uv run python experiment/cli/run_experiment.py --experiment bicubic_x4 --datasets BSD100 --stages evaluate visualize
uv run python experiment/cli/run_experiment.py --experiment realesrgan_x4 --datasets BSD100 --stages evaluate visualize
```

Visualize from existing results without rerunning inference or evaluation:

```bash
uv run python experiment/cli/run_experiment.py --experiment bicubic_x4 --datasets BSD100 --stages visualize --num-examples 12
uv run python experiment/cli/run_experiment.py --experiment realesrgan_x4 --datasets BSD100 --stages visualize --num-examples 12
```

Use `--config /path/to/custom.json` to load a custom config, and `--force-download` to replace existing HR images.

## Dataset discovery
Each dataset must follow `data/<dataset>/HR/*.png`. If `--datasets` is omitted,
all matching dataset folders are discovered automatically. Only BSD100 currently
has a built-in download entry in `configs/experiment_config.json`; other datasets
can be added by placing HR images in the expected layout.

## Extensibility
- Add metrics by implementing a callable and registering its `name`, `direction`,
  and `fn` module path in `configs/experiment_config.json`.
- Add experiments under `experiments` in `configs/experiment_config.json` without
  modifying the evaluator or CLI.