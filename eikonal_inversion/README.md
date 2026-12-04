# Independent arrival-difference Eikonal inversion

Run `eikonal_inversion/eikonal_inversion.py` with the `phd_conda_env_p10` interpreter.
It uses **no neural model, spectra, Green functions, fixed rays, origin times,
or FNN checkpoints**. Existing FNN modules are neither imported nor modified.
Torch is an optional numerical CUDA-array dependency for the GPU solver only;
its autograd, layers and optimizers are not used.

## Configuration and launch

All inversion controls live in **`eikonal_inversion/eikonal_inversion.yaml`**,
with a comment on every parameter. They are separate from the shared
`phd_configuration/config.yaml` used by preprocessing.
Choose `device: cpu` or `device: gpu` in this file. A GPU request fails
explicitly if CUDA is unavailable. CPU source workers use processes and a
conservative memory budget; GPU uses one CUDA context. SciPy L-BFGS-B and its
parameter vector remain on CPU; Eikonal field updates and the discrete adjoint
execute on CUDA when GPU is selected. Device choice is frozen in a run's saved
configuration, so a different choice requires a new run and new device checks.

PyCharm **Run** opens a preprocessing-folder picker and performs an **audit only**.
No real-data optimization starts implicitly. Alternatively:

```bash
python eikonal_inversion/eikonal_inversion.py --preprocessing /path/to/preprocessing --stage audit
python eikonal_inversion/eikonal_inversion.py --run-dir /path/to/inversion_run --stage verify
python eikonal_inversion/eikonal_inversion.py --run-dir /path/to/inversion_run --stage pilot
python eikonal_inversion/eikonal_inversion.py --run-dir /path/to/inversion_run --stage optuna
python eikonal_inversion/eikonal_inversion.py --run-dir /path/to/inversion_run --stage training
python eikonal_inversion/eikonal_inversion.py --run-dir /path/to/inversion_run --stage test
```

`--stage all` advances through every stage in order. Separate stage commands
refuse to run unless prerequisites passed. Run `--help` for paths. Outputs are
written to `<preprocessing>/output/EIKONAL_INVERSION_YYYY-MM-DD_HH-MM-SS/`.
The run contains a snapshot named **`eikonal_inversion.yaml`**, a separate snapshot
of the input preprocessing YAML, and the required `synthetic_tests`,
`gradient_verification`, `pilot`, `optuna`, `training`, `validation`, `test`
directories. Inputs are never copied or changed.

Stop with Ctrl+C, or create a file named `STOP` inside the inversion directory.
Remove `STOP` before resuming the same `--run-dir`. Each accepted L-BFGS iterate
is checkpointed atomically. Completed stages and trials are reused. Interrupted
trials retain their original trial number and parameters. A resumed SciPy solve
starts from the last accepted `a` and remaining iteration budget, rebuilding
L-BFGS curvature history; it is not a bitwise continuation of SciPy's internals.
An exclusive file lock prevents concurrent use of one run. Input/configuration
and implementation hashes prevent reuse of incompatible verification/results.

## Inspected preprocessing schema

* `voxel_info.hd5`, `collections/voxel_info/records/*`: JSON documents with
  `data.value.voxel` (`i,j,k`) and `data.value.coords`. Stored centers must form
  the complete Cartesian grid with i=X, j=Y, k=Z. Different axis spacings and
  singleton cell axes are supported.
* `boundaries.hd5`, `collections/boundaries/events/<status>/<event>/event.json`:
  `data.<status>.cart` is the hypocenter. `event.time` and origin-derived
  `travel_time` are never consumed.
* Station documents: `data.<status>.cart` and
  `station_p_arrival.{time,reliable}`. Only reliable absolute UTC P picks are
  accepted. The differences are computed by datetime subtraction, without
  subtracting large floating-point Unix timestamps or reading window offsets.
* The saved preprocessing `config.yaml` supplies study-area corners and
  **`velocity_model_valianatos`**, selected explicitly. Physical depth is
  derived from its saved local-Z/depth transform. The JSON wrapper's `depth`
  denotes document nesting and is never used as a physical depth.

Out-of-domain points are rejected and audited, never clipped. Conflicting
duplicate station records are excluded. All available reliable boundary picks
are inspected, independently of Fourier acceptance. All unique station pairs
are formed and their ordering is stored.

Only existing **event split IDs**, if present, are read from `tensor_data.hd5`
(or `.hdf5`). Its spectra and accepted-frequency lists are not read. Existing
assignments are preserved. Additional arrival-eligible events are allocated
deterministically across spatial bins toward 80/10/10; otherwise many useful
events would be lost to old spectral filtering. The pilot preserves eligible
published IDs and spatially extends to 10% of training. `datasets.json` and
`input_audit.json` record exact memberships, counts, policy and exclusions.
Test residuals/losses are calculated only after hyperparameter selection and
final training. Verification uses synthetic data and a training event; the
reciprocity audit also uses training/validation geometry, not their picks.

For `2026_11_25_17_54_43`, the read-only audit found 4,480 events, 42,188 station
picks and 218,072 pairs. Training/validation/test have 3,584/448/448 events;
pilot has 358. All 537/67/67 eligible published assignments were retained.
There are 43 excluded out-of-domain station records and 98 events left with
fewer than two in-domain reliable stations.

## Objective and gradients

The independent unknowns are the shared dense `(Nx,Ny,Nz)` array `a`. A stable
`scipy.special.expit` gives `S=Smin+(Smax-Smin)*sigmoid(a)`. Bounds are slowness
factors, default 0.8/1.2 times reference slowness. Positive symmetric factors
are required to retain the specified `a=0 -> Sref` initialization.

The default arrival loss averages squared pair residuals within each event,
then averages events. `arrival_weighting: pairs` instead averages all pairs.
Pairs from the same event are explicitly treated as correlated observations.
The spatial term averages squared **a** differences over unique face neighbors.
Optional distance weights are `(geometric_mean_spacing / axis_spacing)^2`.
The prior is `mean(((S-Sref)/Sref)^2)`. Both are dimensionless, while arrival
loss is in seconds squared. Each weighted contribution is logged separately.

CPU uses first-order Godunov Fast Marching on vertices interpolated from cell
slownesses. CUDA uses converged Godunov relaxation for the same equations.
Off-grid sources initialize the containing vertices with local slowness
quadrature about a virtual zero-time point. Receivers use trilinear sampling.
The CPU adjoint reverses the causal accepted-node order. For an active stencil,
`q_j=(T-t_j)/h_j^2`, so `dT/dt_j=q_j/sum(q)` and `dT/dS=S/sum(q)`.
Source-seed quadrature derivatives, both stations in each pair, the transpose
cell/vertex interpolation and `dS/da` are included. CUDA solves the corresponding
implicit adjoint. Failed convergence returns no gradient.

This is **first order**, rather than a port of the second-order Julia solver.
Source quadrature and interpolation introduce finite-grid error. The mandatory
homogeneous refinement test checks convergence and the configured accuracy
threshold; its finest test case has approximately 8% relative travel-time error.
An adjoint passing finite differences proves consistency with this numerical
operator, not negligible discretization error in a 5-km real-data grid.
`solver.refinement` refines numerical vertices while keeping the same voxel
unknowns. Resolution-dependent scientific conclusions need a grid-convergence
study at the chosen real-data resolution.

Continuous reciprocity does not guarantee exact reciprocity of this off-grid
discretization. `source_mode: auto` first checks reference and heterogeneous
fields at real geometry. Failed checks retain event sources. Explicit station
mode cannot bypass that gate. Station mode groups receiver forcing so one
adjoint per unique station suffices; fields are recomputed after every change
of `a`, and tapes are recomputed rather than all retained in RAM.

## Verification and optimization

The verification gate includes homogeneous anisotropic-grid convergence,
off-grid source sampling, finite differences of selected parameters and three
directions at multiple step sizes, and synthetic inversions with/without
station-pick noise. Synthetic truth uses twice as many parameter cells as the
inversion and the same physical numerical vertex spacing. It is not the
identical forward/inverse parameterization. Both loss reduction and recovered
slowness error must improve. A real training event checks the actual geometry
and chain rule. GPU runs additionally compare CPU/GPU predictions and gradients.

Pilot uses only pilot training gradients and lambda1=lambda2=0, with initial and
final diagnostic validation. Every Optuna trial and final inversion starts from
zero `a`; the pilot estimate never initializes a trial. Optuna includes a zero-
regularization baseline and logarithmic lambda searches. Its objective is
**validation arrival loss only**. The configured trial count includes baseline.
SQLite persists all trial states. Final inversion uses training only; validation
and test have no optimizer or gradient updates. Optuna trial models and the final
model may stop at the configured iteration budget without satisfying convergence
tolerances; optimizer status is retained rather than reported as convergence.

## Results

Every fit stores `result.hd5`, `checkpoint.npz`, accepted-iteration
`history.jsonl`/`history.hd5`, `summary.json`, and figures. HDF5 contains initial
and final a/S/Vp, depths, bounds, coordinates, sigmoid, percent changes, all
observed/predicted pair differences and residuals. Logs separate losses,
weighted terms, data/regularization gradient norms, RSS, source memory estimates,
workers and elapsed times. Distributions and XY/XZ/YZ sections are generated.
Final training also stores a reproducible stochastic diagonal `J^T W J`
sensitivity estimate. It is **data-only**, distinct from residual-dependent loss
gradients and regularization gradients, and its probe count/seed are recorded.

## References

The discrete-forward-first / causal-adjoint approach was checked against
[Zunino, Keating & Fichtner (2025), DOI 10.1093/gji/ggaf283](https://doi.org/10.1093/gji/ggaf283)
and the authors' [preprint](https://arxiv.org/abs/2501.13532).
[EikonalSolvers.jl](https://github.com/GinvLab/EikonalSolvers.jl) is the
algorithmic reference for discrete adjoints and source-parallel computation.
Its second-order source-refined implementation is different from the present
first-order CPU/CUDA discretization; no Julia source was copied or executed.

## Running from PyCharm or another working directory

Open this folder's Python launcher and select **Run**, using the
`phd_conda_env_p10` interpreter. Imports and default YAML paths are resolved
relative to the launcher, so no module or working-directory setting is needed.
The default action is an input audit; continue with the printed `--run-dir`
and `--stage verify`, followed by the stages above, or `--stage all`.

The folder picker accepts either a specific preprocessing run or its parent
`Events` directory. When the parent is selected, a second window lists its valid
runs; select one and click **Open selected run**. Required YAML/HDF5 inputs are
checked before any output directory is created. For explicit command-line use:
`--preprocessing /media/iarv/Samsung/Events/2026_11_25_17_54_43`.

## CUDA source batching

`solver.gpu_batch_size: 32` solves independent events concurrently on the GPU
with one shared slowness field. Fixed source/receiver geometry is cached on
CUDA. Event-mode loss and adjoint reuse the same forward tape in each batch.
Station-mode solves and sensitivity probes also use source batches. Completed
fields are released batch by batch. The source-memory budget and available VRAM
cap the effective batch size; `solver.workers` remains a CPU process setting.

Float64, the Godunov stencil, point-source quadrature, interpolation, losses,
normalization and the 1e-12 forward/adjoint convergence criteria are unchanged.
Old saved configurations without `gpu_batch_size` use the implicit value 32,
without adding a key to their input fingerprints. Stop the existing process
normally and resume the same `--run-dir` to use the accelerated implementation.
Already running Python processes retain their loaded implementation.

On 64 real training events (20x20x5 voxels, RTX 4060 Ti), the previous sequential
CUDA objective/gradient evaluation took 9.02 s, versus a warm median 0.246 s
with batches of 32: approximately 36.6x faster for that evaluation. Maximum
differences in predicted time differences and gradients were below 1.8e-15 s
and 1.4e-17. This is not a measurement of full inversion speed, which also
depends on input loading, validation and optimizer iterations. Timings for batch
sizes 1/8/16/32/64 are saved in `diagnostics/eikonal_gpu_batching.json`.
