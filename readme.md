# EarthGreenNet

The EarthGreen-Net implementation for seismic voxel slowness inversion is in
[`earthgreen/`](earthgreen/README.md). It reads the seismic preprocessing HDF5 directly.

## FNN training workflow

```bash
python -m pip install -r requirements-earthgreen.txt
python -m earthgreen.workflow /path/to/create_input_tensor_files.hd5 \
  --config configuration.json --output /path/to/new_run
```

Use `--stage exploration`, `--stage optuna`, `--stage final` or `--stage test`
to run one stage at a time, in that order. Start with a new output directory for
exploration and reuse the same input, configuration and output directory for the
following stages. The default, `--stage all`, runs the full workflow.

The JSON file controls the seed, device, optimizer, scheduler, exploration and
Optuna budget. A completed preprocessing archive supplies the fixed training,
validation and test event IDs. The default output directory is
`outputs/fnn_workflow` beside the archive.

The earlier single-run trainer, checkpoint-based tuner and gradient diagnostics
are documented in [the package README](earthgreen/README.md).

The legacy GDP notebooks and their `dataset/` folder have been removed.
EarthGreen-Net uses the seismic HDF5 as its input and requires no notebooks.
Cross loss uses only the frequencies approved by each stored station pair's
`common_freqs[valid_frequency_mask]`. The workflow records the exact fit and test
frequencies in `fit_frequencies.json` and `test_frequencies.json`.
See [the package documentation](earthgreen/README.md) for physics, data selection,
training settings, diagnostics and Optuna usage.

All three production losses now use global means: cross over valid pair/frequency
observations, spatial over directed neighbor edges, prior over represented voxels.
