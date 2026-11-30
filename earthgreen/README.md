# EarthGreen-Net

PyTorch implementation of the supplied EarthGreen-Net diagram. The legacy GDP
notebooks and their CSV dataset have been removed. Training reads seismic HDF5 directly.

The only trainable tensor is `a[k]`, one logit per observed voxel. Fixed buffers
hold the physical profiles and neighbor indices. The forward pass computes
`S = S_min(z) + (S_max(z)-S_min(z))*sigmoid(a)`, `T = sum(Lk*S)` and
`G = exp(-i*2*pi*f*T)`. Slowness uses s/km, lengths km, time seconds and frequency Hz.
Initialization uses the logit of `S_ref` within the supplied bounds.

The objective uses global **means**:

```
N_obs = sum_events sum_station_pairs number_of_used_frequencies
cross = sum_events sum_station_pairs sum_used_frequencies |D1*G2-D2*G1|^2 / N_obs
spatial = sum_directed_neighbor_edges (S[k]-S[j])^2 / N_edges
prior = sum_k (S[k]-S_ref[k])^2 / N_voxels
total = cross + lambda_spatial*spatial + lambda_prior*prior
```

Each unordered station pair occurs once. Spatial edges use the directed six-neighbor
grid stencil, so each adjacent voxel pair contributes twice. Only voxels present
in the loaded rays are represented; this file does not provide a complete study
area grid. Missing voxels are not bridged by the spatial term. Cross weights
default to one; `cross_loss` also accepts explicit nonnegative weights. The CLI
uses unit weights and reads `lambda1: 1.0` (spatial) and `lambda2: 0.1`
(prior) from the input directory’s `outputs/configuration.yaml`. Use `--config` to select another
training YAML, or `--lambda-spatial` / `--lambda-prior` to override its values.
The velocity model still comes from the preprocessing run's configuration.
The earlier 1000-epoch baseline used lambda1=0.01 and lambda2=0.001; its saved
configuration retains those values. The 10/100 comparison starts from the same
reference-derived logits with Adam lr=0.01 and writes a separate run folder.

## Staged FNN workflow

Run `python -m earthgreen.workflow INPUT.hd5 --config configuration.json --output RUN_DIR`
from the repository root. The preprocessing stage's HDF5 metrics document must
contain `dataset_split.sets.<split>.event_ids` for all three splits. Use a completed
archive and a new output directory. The velocity profile is read from the input
directory's `config.yaml` unless `velocity_config` is set in the training JSON.
The default seed is 42. Each sampled trial and the baseline run for 1000 epochs
by default, controlled by `optuna.epochs`.

Pass `--stage exploration`, `--stage optuna`, `--stage final` or `--stage test`
to execute a single stage. Start with a new run directory for exploration and
reuse the same input archive, training configuration and run directory for the
remaining stages. Optuna reads `search_ranges.json`, final fitting reads
`best.json`, and test reads `final/final_state.npz`. Omit `--stage` or use
`--stage all` to run all four stages in order.

1. **Exploration.** Sample 10% of the training events by default, rounding to the
   nearest event with a minimum of one. Fit the cross loss alone. For each
   regularizer, multiply the median positive cross-to-regularizer ratio by the
   configured lower and upper factors. Use the configured fallback when the
   observed ratio cannot define a valid range.
2. **Optuna.** Fit the complete training split in each trial, with one additional
   zero-weight baseline. Positive weights use logarithmic sampling. Score each
   epoch after the optimizer update using the mean cross loss on validation
   events. The minimum score determines the saved best checkpoint and trial rank.
   Validation spatial and prior losses are evaluated at the updated parameters
   on the fitting geometry for diagnosis.
3. **Final fitting.** Use the winning weights and the winning checkpoint's epoch
   to train a fresh model on training and validation events together.
4. **Test.** Read the held-out rays after final fitting and evaluate the mean cross
   loss. Voxels shared with the fitted model use its learned parameters. Voxels
   first encountered in test use the reference slowness.

Each fit starts from zero offsets around the reference logits with a fresh Adam
optimizer and StepLR scheduler. Cross loss is averaged over approved pair-frequency
samples. Spatial and prior losses are averaged over directed neighbor edges and
represented voxels of that fit. Voxels outside those paths remain at the reference.
The seeded sampler runs trials serially. PyTorch requests deterministic algorithms
and warns if an operation has no deterministic implementation for the chosen device.
Console records identify the split loading, exploration, Optuna baseline and
sampled trials, per-epoch validation, final training and test stages. Training
losses in the history use the parameters before the epoch update. Validation
losses use the updated parameters.

The run directory includes:

- `configuration.json`, `datasets.json` and frequency selections for reproducibility.
- `search_ranges.json`, `study.sqlite3`, `trials.csv` and `best.json` for model selection.
- Per-fit initial and final arrays for offsets, slowness and velocity, plus
  `history.jsonl`, `loss_curves.png` and a `checkpoint.pt`. Each validation trial
  also saves `best_checkpoint.pt` and `best_state.npz`.
- `test.json` with the independent test loss and sample count, and `test_state.npz`
  with the parameter values used on the test rays.

## Data source

The inspected file is:

```
/media/iarv/Samsung/Events/2026_11_25_17:54:43/create_input_tensor_files.hd5
```

The reader opens it read-only and reads native arrays under
`/files/<run>/<event>/<station>/<station>_FNN.npz/`. It selects stations in
`/collections/create_input_tensor_files/events/included` with complete tensors.
Voxel identity comes from `voxel_id`, coordinates from `tensor`, ray lengths from
`Lk`, and spectral observations from `D_phase`. Spatial coordinates are already
`study_area_cartesian` in km and are not reprojected. Depth profiles use the stored
`z` coordinate for custom profiles. For the velocity model, local z is converted
to geographic depth using the study-area top and bottom corners in the YAML.
Rays marked `phase_available=False` are excluded with a reported count, since
they cannot contribute phase observations.

**The model consumes normalized complex station phases.**
The implemented cross loss uses `D_phase = D/abs(D)`, even when pair records also
contain amplitude-bearing `D1`/`D2` arrays. It is a
phase-only version of the diagram's data term. It assumes station responses and
phase timing have been corrected consistently during preprocessing.

Both `phase_defined_mask` and `fnn_frequency_mask` must pass. DC is excluded.
Station pairs must have the same event, phase component and common UTC reference.
The approved frequency set comes exclusively from each stored
`/files/<run>/<event>/station_pairs/*_FNN_phase.npz` group:
`freqs = common_freqs[valid_frequency_mask]`. The stored `freqs` must equal this
selection exactly. Frequencies are mapped exactly onto both station phase axes;
missing bins or inconsistent pair UTC references raise an error. No
interpolation or nearest-bin substitution is performed. Pairs without a stored
approval record are excluded. Defined/approved station phase masks and positive
frequency checks can further remove samples, but never add frequencies outside
the stored selection. Training and Optuna save the exact used frequencies,
station indices and source HDF5 group for every pair in `frequency_selection.json`.
Directly constructed synthetic rays retain intersection matching for unit tests.
Incompatible components
are skipped, and incompatible UTC references raise an error.

## Run

Training and Optuna read `outputs/configuration.yaml` beside the input HDF5 by
default. `--config PATH` selects another training YAML. This editable file contains
`lambda1`, `lambda2`, `device` and the `optuna` block. Shared preprocessing and
velocity settings remain in their preprocessing YAML. Historical per-run
`configuration.json` files describe executed runs and are not editable defaults.


Without `--output`, all commands write under `outputs/` next to the input HDF5,
independently of the current working directory. For the inspected input this is
`/media/iarv/Samsung/Events/2026_11_25_17:54:43/outputs/`.
Training uses an `earthgreen` subfolder, tuning uses `optuna_lambdas_TRIALSxEPOCHS`,
and diagnostics use `gradient_analysis_RUN_NAME`. Explicit `--output` overrides
the destination. Named experiment folders preserve separate comparisons.

Use a Python environment with these dependencies:

```bash
conda activate phd_conda_env_p10
python -m pip install -r requirements-earthgreen.txt
python -m earthgreen /path/to/create_input_tensor_files.hd5 --inspect
```

Use this single environment for training, tests and gradient diagnostics. The
requirements include Matplotlib for diagnostic plots; no paths from another
environment need to be added to `sys.path` or `PYTHONPATH`. The root
`requirements.txt` is a historical dependency list for the removed GDP example;
use `requirements-earthgreen.txt` for this package.

By default, training reads the adjacent `config.yaml`, selects its active
`velocity_model`, and uses its piecewise constant **Vp** in km/s:

```
S_ref = 1 / Vp(depth)
S_min = 0.8 * S_ref
S_max = 1.2 * S_ref
```

These are the user's requested ±20% bounds on **slowness**. The study-area
corner mapping converts local z to depth before selecting a velocity layer.
At a layer boundary the deeper layer is used, consistent with preprocessing.
For this run, the selected model is `velocity_model_valianatos` and depth is
`24 - local_z` km. The selected velocity table, coordinate mapping and bound
fraction are stored in the run configuration. No preprocessing files are modified.

```bash
python -m earthgreen /path/to/create_input_tensor_files.hd5 \
  --epochs 100
```

Use `--velocity-config /path/to/config.yaml` to select a different preprocessing
configuration explicitly. To override the velocity-derived bounds with constants:

```bash
python -m earthgreen /path/to/create_input_tensor_files.hd5 \
  --s-min "$S_MIN" --s-max "$S_MAX" --s-ref "$S_REF" \
  --lambda-spatial "$LAMBDA_SPATIAL" --lambda-prior "$LAMBDA_PRIOR" \
  --epochs 100
```

Alternatively supply `--profile profile.json`. The JSON must have four numeric
arrays: `z_km`, `s_min`, `s_max`, `s_ref`. The z coordinates must increase and cover
all loaded voxel centers. Values are linearly interpolated in z; extrapolation
is rejected. At every voxel require `0 < S_min < S_ref < S_max`.

`--max-events N` limits the dataset for an explicit smoke test. It also limits the
voxel set; its output is not a full dataset solution.

Set `device` in the input directory’s `outputs/configuration.yaml` to `cpu` (default), `cuda` for an
NVIDIA GPU, `cuda:1` for a specific GPU, or `auto` to use CUDA when available and
otherwise CPU. `--device` overrides the config, for example `--device cuda`.
Explicit CUDA selection fails early if unavailable. Model buffers, observations
and pair indices use the selected device; NumPy outputs are exported on CPU.
The requested and resolved devices are saved in `configuration.json`.
Both CPU and CUDA use float64/complex128; CPU execution is deterministic.
CUDA requires a compatible CUDA-enabled PyTorch installation and NVIDIA driver.
GPU speed depends on the workload; small per-event computations may have substantial
launch overhead.

Each epoch accumulates gradients across all
events, adds regularization once, and makes one Adam update. Loss history records
the objective **before** that epoch's update; saved slowness is after the final
update. Outputs are `checkpoint.pt` (model, optimizer, voxel mapping and run
configuration), `slowness.npz`, `history.json`, and `configuration.json`.

Tests:

```bash
python -m unittest discover -s tests -v
```

## Read-only loss and gradient diagnostics

```bash
MPLCONFIGDIR=/tmp/earthgreen-mpl python -m earthgreen.diagnose_gradients \
  /media/iarv/Samsung/Events/2026_11_25_17:54:43/outputs/earthgreen_20261129_1000epochs
```

This independent diagnostic reconstructs the initial logits from the saved bounds
and reference, then evaluates the saved final logits on the same input file.
It uses the existing physical kernel and loss functions, with `torch.autograd.grad`
for each raw term, weighted term and total, all with respect to `a_k`. It performs
no optimizer updates and verifies model-state and original-run-file preservation.
It checks voxel ordering, coordinates, edges, initial loss against history, and
final slowness against the saved NumPy output. Historical file identity cannot be
proven because the original training did not record input/source hashes.

Production terms use MEAN. Diagnostics also report raw SUM values. MEAN divides cross by paired frequency
samples, spatial by directed neighbor edges (each unordered pair counted twice),
and prior by represented voxels, retaining the saved lambda values. No training
behavior changes. Outputs include `report.md` with comparative tables,
`results.json` with counts, norms, ratios, gradient cosines and provenance hashes,
`comparison.csv`, `gradients.npz` containing all per-voxel gradient vectors, and
PNG/PDF figures with logarithmic axes. Zero gradients are marked explicitly.
The saved final checkpoint is after the last optimizer update; the last history
entry is before that update, so their losses need not be equal.

Tests cover analytical travel times and kernels, source cancellation, HDF5 loading,
phase masks, gradients, bounded slowness, velocity profile and depth conversion,
and recovery of a small synthetic model. They do not
establish recovery quality on real observations. Phase wrapping and the geometry
can yield nonunique solutions; physical bounds, regularization, and subsequent
validation on held-out events need to be chosen for the study.

## Optuna search for lambda1 and lambda2

```bash
conda activate phd_conda_env_p10
python -m pip install -r requirements-earthgreen.txt
MPLCONFIGDIR=/tmp/earthgreen-mpl python -m earthgreen.tune \
  /media/iarv/Samsung/Events/2026_11_25_17:54:43/outputs/earthgreen_20261129_1000epochs \
  --trials 10 --epochs 200
```

The `optuna` block in the input directory’s `outputs/configuration.yaml` sets the budget, seed,
validation fraction, evaluation interval and logarithmic search ranges. The
reference run supplies saved physical profiles and the input path; its trained
logits are not reused. Every trial starts from the original reference logits and
a fresh Adam optimizer with the saved learning rate. All physical bounds and
the MEAN training objective are used.

Whole paired events are deterministically split 80/20 into training/validation
with seed 42. Validation phase observations never contribute gradients. Geometry
and profiles for all represented voxels are retained. The objective is the
post-update validation cross SUM divided by its frequency-sample count after
the fixed epoch budget, allowing comparison across different lambda values.
This is validation for hyperparameter selection, not an independent test set.

The first two trials evaluate 0.01/0.001 and the current configured lambda1/lambda2 when within the configured
ranges. A seeded TPE sampler uses four startup trials in total. Trials run
sequentially without pruning, so all completed trials receive the same budget.
SQLite preserves the study; repeat the command to reach the requested **total**
trial count. Changed data, code or settings require a new output directory.
To increase the total trial count in an existing study, pass its existing
directory with `--output`; otherwise the default folder name follows the new budget.
Resuming preserves results but can change future TPE suggestions relative to an
uninterrupted run. Outputs include `best_params.yaml`, `best.json`, `trials.csv`,
`report.md`, split/provenance metadata, per-trial checkpoints and PNG/PDF figures.
The active training coefficients are not overwritten automatically. A winner
at 200 epochs needs confirmation at the intended 1000-epoch training budget.

The cross denominator counts all approved pair/frequency observations globally;
it is not an equal-weight average of event or pair means. Spatial means use the
directed edge count; the spatial contribution is zero when there are no edges.
Weights W default to one; weighted cross residuals are divided by N_obs, not
by the sum of weights. Training records loss_reduction and all denominators in
configuration.json. Optuna records the reduction in study_config.json.
Historical SUM checkpoints and studies are preserved; their lambda rankings do
not directly apply to MEAN training. Use a new study folder for the new objective.
