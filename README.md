# Minimal SISR experiment pipeline

This folder contains the group-written scripts for the BSD100 x4 experiment:

1. Download BSD100 HR images.
2. Generate LR images using BasicSR's MATLAB-compatible bicubic downsampling.
3. Generate a Bicubic interpolation x4 baseline.
4. Run the official pretrained ResShift `bicsr` x4 inference script.
5. Evaluate both SR methods against HR using RGB PSNR and RGB SSIM.
6. Save simple HR/LR/Bicubic/ResShift comparison panels.

## Expected project layout

```text
SISR-Project/
├── external/
│   └── ResShift/                 # Official ResShift repository
└── experiment/
    ├── data/
    │   ├── HR/                   # Downloaded BSD100 HR images
    │   └── LR/                   # Bicubic-degraded inputs (x4)
    ├── results/
    │   ├── SR/
    │   │   ├── Bicubic_x4/
    │   │   └── ResShift_x4/
    │   ├── metrics/
    │   └── visualizations/
    ├── scripts/
    └── requirements.txt
```

The original HR files are not overwritten. During preparation, each image is cropped only at its bottom/right edges to make both dimensions divisible by 4. The same crop is used when calculating metrics.

## Environment

Use the Python environment in which the official ResShift repository and its dependencies are installed. The scripts invoke the official `external/ResShift/inference_resshift.py` using the current Python interpreter (`sys.executable`).

Install the additional experiment dependencies into that same environment:

```bash
uv pip install -r experiment/requirements.txt
```

BasicSR must be importable from `external/ResShift` in that environment. Follow the official ResShift installation instructions for PyTorch, CUDA, xformers, and the repository dependencies.

## Run

From the project root:

```bash
.venv/bin/python experiment/scripts/run_pipeline.py --download
```

If BSD100 HR images already exist in `experiment/data/HR/`:

```bash
.venv/bin/python experiment/scripts/run_pipeline.py
```

On Windows, use `.venv\\Scripts\\python.exe`.

## Outputs

- `data/HR/`: original downloaded HR images.
- `data/LR/`: LR images generated with MATLAB-compatible bicubic downsampling x4.
- `results/SR/Bicubic_x4/`: Bicubic interpolation x4 baseline.
- `results/SR/ResShift_x4/`: output from the official pretrained ResShift `bicsr` model.
- `results/metrics/`: per-image metrics, mean metrics, and timing JSON files.
- `results/visualizations/`: comparison panels.

## Evaluation protocol

PSNR and SSIM are computed on RGB images, without border shaving. HR images are cropped at the bottom/right to dimensions divisible by the scale factor. The reported ResShift wall time includes model startup/loading; Bicubic timing measures interpolation only, so these timings are not a strict like-for-like speed comparison.

`bicsr` is the pretrained ResShift model for bicubic-degraded inputs. It is not the Bicubic interpolation baseline.
