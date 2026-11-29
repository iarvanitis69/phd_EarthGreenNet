# EarthGreen-Net

PyTorch implementation of the supplied EarthGreen-Net diagram. The earlier GDP
notebooks remain independent of this package.

The only trainable tensor is `a[k]`, one logit per observed voxel. Fixed buffers
hold the physical profiles and neighbor indices. The forward pass computes
`S = S_min(z) + (S_max(z)-S_min(z))*sigmoid(a)`, `T = sum(Lk*S)` and
`G = exp(-i*2*pi*f*T)`. Slowness uses s/km, lengths km, time seconds and frequency Hz.
Initialization uses the logit of `S_ref` within the supplied bounds.

The objective is the **sum**, as in the diagram:

```
cross = sum_events sum_station_pairs sum_common_valid_frequencies |D1*G2-D2*G1|^2
spatial = sum_k sum_j_in_neighbors(k) (S[k]-S[j])^2
prior = sum_k (S[k]-S_ref[k])^2
total = cross + lambda_spatial*spatial + lambda_prior*prior
```

Each unordered station pair occurs once. Spatial edges use the directed six-neighbor
grid stencil, so each adjacent voxel pair contributes twice. Only voxels present
in the loaded rays are represented; this file does not provide a complete study
area grid. Missing voxels are not bridged by the spatial term. Cross weights
default to one; `cross_loss` also accepts explicit nonnegative weights. The CLI
uses unit weights and reads `lambda1: 0.01` (spatial) and `lambda2: 0.001`
(prior) from `phd_configuration/config.yaml`. Use `--config` to select another
training YAML, or `--lambda-spatial` / `--lambda-prior` to override its values.
The velocity model still comes from the preprocessing run's configuration.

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

**This file contains normalized complex phases, not full amplitude spectra.**
Consequently the implemented cross loss uses `D_phase = D/abs(D)`. It is a
phase-only version of the diagram's data term. It assumes station responses and
phase timing have been corrected consistently during preprocessing.

Both `phase_defined_mask` and `fnn_frequency_mask` must pass. DC is excluded.
Station pairs must have the same event, phase component and common UTC reference.
Frequency matching uses the exact intersection of stored frequency bins; no
interpolation or nearest-bin substitution is performed. Incompatible components
are skipped, and incompatible UTC references raise an error.

## Run

Use a Python environment with these dependencies:

```bash
python -m pip install -r requirements-earthgreen.txt
python -m earthgreen /path/to/create_input_tensor_files.hd5 --inspect
```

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
  --epochs 100 --output outputs/earthgreen
```

Use `--velocity-config /path/to/config.yaml` to select a different preprocessing
configuration explicitly. To override the velocity-derived bounds with constants:

```bash
python -m earthgreen /path/to/create_input_tensor_files.hd5 \
  --s-min "$S_MIN" --s-max "$S_MAX" --s-ref "$S_REF" \
  --lambda-spatial "$LAMBDA_SPATIAL" --lambda-prior "$LAMBDA_PRIOR" \
  --epochs 100 --output outputs/earthgreen
```

Alternatively supply `--profile profile.json`. The JSON must have four numeric
arrays: `z_km`, `s_min`, `s_max`, `s_ref`. The z coordinates must increase and cover
all loaded voxel centers. Values are linearly interpolated in z; extrapolation
is rejected. At every voxel require `0 < S_min < S_ref < S_max`.

`--max-events N` limits the dataset for an explicit smoke test. It also limits the
voxel set; its output is not a full dataset solution. Execution is deterministic
on CPU with float64/complex128. Each epoch accumulates gradients across all
events, adds regularization once, and makes one Adam update. Loss history records
the objective **before** that epoch's update; saved slowness is after the final
update. Outputs are `checkpoint.pt` (model, optimizer, voxel mapping and run
configuration), `slowness.npz`, `history.json`, and `configuration.json`.

Tests:

```bash
python -m unittest discover -s tests -v
```

Tests cover analytical travel times and kernels, source cancellation, HDF5 loading,
phase masks, gradients, bounded slowness, velocity profile and depth conversion,
and recovery of a small synthetic model. They do not
establish recovery quality on real observations. Phase wrapping and the geometry
can yield nonunique solutions; physical bounds, regularization, and subsequent
validation on held-out events need to be chosen for the study.
