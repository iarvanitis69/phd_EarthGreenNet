# EarthGreenNet

The EarthGreen-Net implementation for seismic voxel slowness inversion is in
[`earthgreen/`](earthgreen/README.md). It reads the seismic preprocessing HDF5 directly.
Select CPU or NVIDIA GPU training with `device: cpu`, `cuda`, `cuda:N`, or `auto`
in the input directory’s `outputs/configuration.yaml`; `--device` overrides this setting.
For read-only initial-versus-final gradient diagnostics, run
`python -m earthgreen.diagnose_gradients outputs/earthgreen_20261129_1000epochs`.
See the package README for reports, normalization definitions and reproducibility checks.
Optuna tuning is available through `python -m earthgreen.tune RUN_DIR`, with a
fixed event validation split and search settings in the YAML `optuna` block.
Training, diagnostics and tuning default to subfolders of `outputs/` beside the
input HDF5. An explicit `--output` overrides this destination.

## Setup and training

```bash
conda activate phd_conda_env_p10
python -m pip install -r requirements-earthgreen.txt
python -m earthgreen /path/to/create_input_tensor_files.hd5 --epochs 1000
```

The legacy GDP notebooks and their `dataset/` folder have been removed.
EarthGreen-Net uses the seismic HDF5 as its input and requires no notebooks.
Cross loss uses only the frequencies approved by each stored station pair's
`common_freqs[valid_frequency_mask]`. New training runs and Optuna studies record
the exact used samples in `frequency_selection.json`.
See [the package documentation](earthgreen/README.md) for physics, data selection,
training settings, diagnostics and Optuna usage.

All three production losses now use global means: cross over valid pair/frequency
observations, spatial over directed neighbor edges, prior over represented voxels.
The current configuration uses lambda1=1.0 and lambda2=0.1. Earlier SUM results
remain historical records. No new real-data training was run for this change.
