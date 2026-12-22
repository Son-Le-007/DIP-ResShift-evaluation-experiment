# Refactor notes

- The current BSD100 bicubic x4 workflow is the implemented path.
- Dataset layout is now `experiment/data/<dataset>/HR` and `LR/<experiment>`.
- Result layout is now `experiment/results/<experiment>/<dataset>/{SR,metrics,visualizations}`.
- `prepare_data.py` now creates LR only; Bicubic SR is a method output under `SR/bicubic`.
- Evaluation and visualization iterate over configured methods and metrics.
- The main pipeline calls Python functions directly; only ResShift inference invokes the official external script as a subprocess.
- Download is opt-in (`--download`); no automatic download occurs.
- The RealESRGAN config is a documented placeholder until its degradation implementation and exact ResShift inference protocol are added.
