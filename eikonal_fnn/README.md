# Coordinate FNN with Eikonal arrival-difference inversion

`eikonal_fnn/eikonal_fnn.py` is a separate application. The direct voxel inversion in
`eikonal_inversion.py` and every module under `eikonal_inversion/` are unchanged.
Shared functions read the same `boundaries.hd5`, `voxel_info.hd5` and saved
preprocessing YAML, construct the same event splits, solve the same Eikonal
equations, and calculate the same arrival/spatial/prior losses.

## Settings and device

Edit **`eikonal_fnn/eikonal_fnn.yaml`**. Every setting has a comment.
`inversion_config` selects the physical configuration, by default the existing
`../eikonal_inversion/eikonal_inversion.yaml` relative to the FNN YAML. Set `device: cpu` or `device: gpu`. In GPU mode both
the FNN and the numerical Eikonal/adjoint run on CUDA. The shared NumPy loss
assembly/regularization and interchange with the custom backward remain on
CPU. A CUDA request fails explicitly if the GPU is unavailable. CPU and CUDA
paths use float64. `torch_threads` controls CPU FNN threads; source worker/RAM
controls come from the physical configuration. No real-data training starts
when running the root file without an explicit stage.

The reference P model is the Valianatos model in the saved preprocessing YAML.
The FNN uses precisely the same slowness bounds, depth transform, study-area
coordinates (X north, Y east, Z up), solver refinement and normalization as
the direct inversion. No spectra, Green functions, fixed rays or earthquake
origin times are used.

## Matched primary comparison

For a paired comparison, provide the direct inversion run with `--baseline-run`
or the `baseline_run` YAML setting. The FNN reads that run's saved physical
configuration, checks input hashes, verifies **exact training/validation/test/
pilot memberships**, and inherits the final model's lambda1/lambda2 (or the
saved Optuna winner if final inversion has not yet been run). These inherited
coefficients override the standalone FNN lambda defaults. They are frozen in
the FNN manifest; changing the baseline's coefficients requires a new FNN run.
Both primary models start at the same reference slowness. Baseline results are
read only and are never overwritten, including during comparison.

Without a baseline run, the physical configuration and deterministic split
function reproduce the direct method's inputs. The FNN uses its YAML lambda
values; no direct-method comparison results are invented. The paired comparison
stage requires a completed direct final inversion and frozen hyperparameters.
Use the direct final model before creating the FNN run when comparing final
results, so the common coefficients are already determined.

```bash
python eikonal_fnn/eikonal_fnn.py --baseline-run /path/to/EIKONAL_INVERSION_run --stage audit
python eikonal_fnn/eikonal_fnn.py --run-dir /path/to/EIKONAL_FNN_run --stage verify
python eikonal_fnn/eikonal_fnn.py --run-dir /path/to/EIKONAL_FNN_run --stage train
python eikonal_fnn/eikonal_fnn.py --run-dir /path/to/EIKONAL_FNN_run --stage test
python eikonal_fnn/eikonal_fnn.py --run-dir /path/to/EIKONAL_FNN_run --stage compare
```

Alternatively `--preprocessing /path/to/preprocessing` selects inputs directly.
PyCharm **Run** opens a preprocessing-folder picker and performs an audit only.
`--stage all` runs the numerical gates, common-coefficient FNN training, optional
secondary experiment, frozen validation/test and paired comparison when a
completed baseline is available.

## Network and chain rule

Each voxel center is normalized to [-1,1] using the study-area domain bounds.
The default MLP is **3 -> 128 Tanh -> 128 Tanh -> 128 Tanh -> 1 linear**.
Hidden widths/depth and activation are configurable. The complete voxel field
`a` is recomputed by the shared coordinate FNN for every optimizer update.
Only linear-layer **weights and biases** are trainable; coordinates are a fixed
buffer and neither `a` nor `S` is a Parameter. The default has 33,665 trainable
parameters, compared with one parameter per voxel in the direct method.

Hidden weights are Xavier initialized. The output weight and bias are exactly
zero, hence `a=0` everywhere and the existing symmetric sigmoid law gives the
same reference slowness. Hidden gradients are zero for the very first update
because the output weights are zero; after the output layer moves they become
nonzero. This is expected, and explicitly tested.

`AdjointLoss` is a custom PyTorch backward around the **unchanged** discrete
objective. Its forward returns the three separate existing losses. Its backward
combines their gradients using the upstream coefficients, including the
Eikonal discrete adjoint, both stations in each pair, source initialization,
receiver interpolation, sigmoid derivative, spatial and prior derivatives.
Torch then propagates the resulting `dL/da` through the coordinate MLP to its
weights and biases. Higher derivatives through this bridge are unsupported.

Mandatory verification checks homogeneous convergence and the voxel adjoint,
then finite-differences selected weights/biases in **every layer** and two
parameter-space directions at several epsilon values. A copy with perturbed
output weights allows hidden-layer derivatives to be checked without modifying
the actual reference initialization. Checks include synthetic and real training
geometry. GPU runs additionally check CPU/CUDA losses and weight gradients.
Verification uses a pilot training event; validation/test picks are not used in
these derivative checks. A failed gate blocks optimization.

The same first-order numerical accuracy limits documented for the direct
Eikonal solver apply here. Passing gradient checks establishes consistency with
that discretization and does not eliminate its finite-grid travel-time error.
Baseline source mode is retained for comparison, and station-source mode cannot
bypass the numerical reciprocity check.

## Training, optional Optuna and held-out data

Adam optimizes network weights/biases using the **full training event set**.
Each epoch records post-update training/validation arrival loss and RMSE, all
three loss terms and weighted contributions, parameter-gradient norm, timing,
device and parameter count. Validation is forward-only. Final checkpoints are
used for evaluation; there is no implicit validation-driven checkpoint choice.

The primary experiment always uses common coefficients. Set
`optuna.enabled: true` before creating a run to enable a distinct secondary
experiment. Optuna searches learning rate, width, depth and activation choices;
`tune_regularization: true` also searches lambda1/lambda2 logarithmically.
Every independent trial starts from a newly initialized FNN/reference slowness
and uses the same validation events. The objective is **validation arrival loss
only**. SQLite persists trials, and completed trials are not repeated.

With Optuna enabled, the stage sequence adds:

```bash
python eikonal_fnn/eikonal_fnn.py --run-dir /path/to/run --stage optuna
python eikonal_fnn/eikonal_fnn.py --run-dir /path/to/run --stage tuned-training
python eikonal_fnn/eikonal_fnn.py --run-dir /path/to/run --stage test
python eikonal_fnn/eikonal_fnn.py --run-dir /path/to/run --stage compare
```

The winning settings receive a **fresh** full final fit. The common-coefficient
fit is preserved separately. Test evaluation is blocked until both experiments
and hyperparameter selection finish. Both test models are frozen; no optimizer
is used and no test result feeds Optuna. The comparison labels primary common
regularization and secondary independently tuned results explicitly.

## Outputs and continuation

Outputs are under
`<preprocessing>/output/EIKONAL_FNN_<date>_<time>/`. They include saved FNN and
physical YAML configurations, input provenance, datasets, verification reports,
`training/`, optional `optuna/` and `tuned_training/`, validation/test outputs,
and `comparison/`. Data archives and direct-inversion outputs are never copied
or changed. Checkpoints retain weights, fixed coordinate buffer, Adam state,
epoch, architecture and input signature. Ctrl+C or a run-local `STOP` file stops
execution; remove `STOP` and resume the same `--run-dir`. Each completed epoch
is persisted, and incompatible inputs/configuration/code prevent resume.

HDF5 results reuse the direct method's dense initial/final a/S/Vp fields,
coordinates, bounds, observed/predicted differences and residuals. The file is
labeled as an FNN result and additionally contains the network state and true
weight/bias parameter count. Learning curves, residual/parameter distributions
and XY/XZ/YZ model sections are generated.

The paired CSV/JSON table reports initial/final arrival and total losses,
spatial/prior terms, RMSE, computation time and parameter counts on training,
validation and test. `protocol.json` records generalization gaps and common
physical assumptions. Velocity-change distributions and a 3-D velocity
comparison HDF5 are saved. Missing frozen baseline evaluation files may be
computed forward-only and saved **inside the FNN comparison directory**.
The methods use different optimizers (direct SciPy L-BFGS-B versus FNN Adam),
so epochs and L-BFGS iterations are not equivalent work budgets. Actual elapsed
times and configured budgets are recorded rather than claiming equal work.

## Running from PyCharm or another working directory

Open this folder's Python launcher and select **Run**, using the
`phd_conda_env_p10` interpreter. Imports and default YAML paths are resolved
relative to the launcher, so no module or working-directory setting is needed.
The default action is an input audit; continue with the printed `--run-dir`
and `--stage verify`, followed by the stages above, or `--stage all`.

Selecting the parent `Events` directory opens a list of its valid preprocessing
runs. Choose one and click **Open selected run**. Input validation happens before
creating any FNN output directory. A specific run passed with `--preprocessing`
is validated directly and does not require a display.

CUDA acceleration is shared with the direct method. The physical configuration
accepts `solver.gpu_batch_size: 32`; this batches independent event solves and
reuses each forward tape for its adjoint, without changing FNN gradients or
loss normalization. The memory budget caps concurrency automatically. Existing
saved physical configurations without the setting use the same implicit 32.
