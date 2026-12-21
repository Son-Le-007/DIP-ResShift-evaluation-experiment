# ResShift experiment pipeline

This folder contains the group-written scripts for the BSD100 x4 experiment:

1. Prepare BSD100 HR images.
2. Generate LR images using BasicSR's MATLAB-compatible bicubic downsampling.
3. Generate a Bicubic interpolation x4 baseline.
4. Run the official pretrained ResShift `bicsr` x4 inference script.
5. Evaluate both SR methods against HR using RGB MSE, PSNR, and SSIM.
6. Save HR/LR/Bicubic/ResShift comparison panels and metric plots.

## Expected project layout

```text
SISR-Project/
├── external/
│   └── ResShift/                 # Official ResShift repository
├── experiment/
│   ├── data/
│   │   ├── HR/                   # BSD100 HR images
│   │   └── LR/                   # Bicubic-degraded inputs (x4)
│   ├── results/
│   │   ├── SR/
│   │   │   ├── Bicubic_x4/
│   │   │   └── ResShift_x4/
│   │   ├── metrics/
│   │   └── visualizations/
│   └── scripts/
├── pyproject.toml
└── uv.lock
```

The original HR images are not overwritten. During preparation, images are cropped only at their bottom/right edges to make both dimensions divisible by the scale factor. The same dimensions are used when calculating metrics.

## Environment

From the project root, install the project dependencies:

```bash
uv sync
```

The environment includes the dependencies required by the experiment scripts and official ResShift integration. Follow the official ResShift installation requirements for compatible PyTorch, CUDA, and xformers configurations.

## Dataset setup

**Note:** The `--download` option currently has a bug. Download BSD100 separately and manually copy its HR images into:

```text
experiment/data/HR/
```

Ensure the directory contains the BSD100 PNG images before running the pipeline.

## Run

From the project root:

```bash
uv run python experiment/scripts/run_pipeline.py
```

The pipeline automatically prepares the LR dataset, generates both SR outputs, evaluates the results, and creates visualizations.

## Outputs

- `experiment/data/HR/`: BSD100 HR images.
- `experiment/data/LR/`: LR images generated with MATLAB-compatible bicubic downsampling x4.
- `experiment/results/SR/Bicubic_x4/`: Bicubic interpolation x4 baseline.
- `experiment/results/SR/ResShift_x4/`: Output from the official pretrained ResShift `bicsr` model.
- `experiment/results/metrics/`: Per-image metrics, summary statistics, and timing JSON files.
- `experiment/results/visualizations/`: Comparison panels and metric plots.

## Evaluation protocol

MSE, PSNR, and SSIM are computed on RGB images without border shaving. HR images are cropped at the bottom/right to match the x4 output dimensions.

The reported ResShift wall time includes model startup/loading, while Bicubic timing measures interpolation only. Therefore, these timings are not a strict like-for-like speed comparison.

`bicsr` is the pretrained ResShift model for bicubic-degraded inputs. It is not the Bicubic interpolation baseline.