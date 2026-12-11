"""Run Phase 1 on fixed, real event and station geometry."""
import argparse
import csv
from datetime import datetime, timedelta
import gzip
import json
from pathlib import Path
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import sparse
import yaml

from forward import Eikonal
from geometry import configured_grid, load_boundaries, load_catalog, ray_matrix, select
from inversion import RaySVD, model_fields


HERE = Path(__file__).resolve().parent


def write_csv(path, rows):
    iterator = iter(rows)
    first = next(iterator)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "wt", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(first))
        writer.writeheader()
        writer.writerow(first)
        writer.writerows(iterator)


def maps(path, volume, grid, label, colors="viridis", limits=None):
    cols = min(5, grid.shape[2])
    fig, axes = plt.subplots((grid.shape[2] + cols - 1) // cols, cols,
                             squeeze=False, figsize=(3 * cols, 3 * ((grid.shape[2] + cols - 1) // cols)),
                             layout="constrained")
    lower = grid.origin
    upper = lower + grid.spacing * grid.shape
    limits = limits or (volume.min(), volume.max())
    for i, ax in enumerate(axes.flat):
        if i >= grid.shape[2]:
            ax.set_visible(False)
            continue
        image = ax.imshow(volume[:, :, i].T, origin="lower", cmap=colors,
                          extent=(lower[0], upper[0], lower[1], upper[1]), vmin=limits[0], vmax=limits[1])
        ax.set_title(f"z = {lower[2] + (i + 0.5) * grid.spacing[2]:g} km")
        ax.set_xlabel("x (km)")
        ax.set_ylabel("y (km)")
    fig.colorbar(image, ax=axes.ravel().tolist(), label=label, shrink=0.8)
    fig.savefig(path, dpi=115)
    plt.close(fig)


def rmse_ms(delta):
    return float(1000 * np.sqrt(np.mean(delta**2)))


def split_events(events, cfg, pilot):
    order = np.random.default_rng(cfg["seed"]).permutation(len(events))
    if pilot:
        held_out = (max(1, round(len(order) * cfg["validation_fraction"]))
                    + max(1, round(len(order) * cfg["test_fraction"])))
        order = order[held_out:held_out + cfg["pilot_events"]]
    n = len(order)
    val = max(1, round(n * cfg["validation_fraction"]))
    test = max(1, round(n * cfg["test_fraction"]))
    if val + test >= n:
        raise ValueError("At least three eligible events are required for an event-level split")
    return [(events[i], split) for split, batch in
            (("test", order[:test]), ("validation", order[test:test+val]), ("training", order[test+val:]))
            for i in batch]


def evaluate_model(truth, reconstructed, reference, active, config):
    anomaly = np.abs(truth - reference) >= config["anomaly_mask_relative"] * reference
    target = truth[anomaly] - reference
    inferred = reconstructed[anomaly] - reference
    recovered = (np.sign(target) == np.sign(inferred)) & (
        np.abs(inferred - target) <= config["anomaly_amplitude_tolerance"] * np.abs(target))

    def rel_l2(model, mask):
        return float(np.linalg.norm((model - truth)[mask]) / np.linalg.norm(truth[mask])) if mask.any() else None

    metrics = {}
    for label, mask in (("all", np.ones(len(truth), bool)), ("active", active), ("anomaly", anomaly)):
        metrics[f"initial_l2_{label}"] = rel_l2(np.full(len(truth), reference), mask)
        metrics[f"final_l2_{label}"] = rel_l2(reconstructed, mask)
    delta_norm = np.linalg.norm(truth - reference)
    metrics.update(anomaly_voxels=int(anomaly.sum()),
                   anomaly_recovered_pct=float(100 * recovered.mean()) if len(target) else None,
                   perturbation_relative_l2=float(np.linalg.norm(reconstructed-truth) / delta_norm) if delta_norm else None)
    return anomaly, metrics


def run(args):
    started = perf_counter()
    config = yaml.safe_load(args.config.read_text())
    grid, corners = configured_grid(args.grid)
    audit = {}
    records = load_boundaries(args.boundaries) if args.boundaries else load_catalog(args.catalog, corners, grid, audit)
    events, sites = select(records, grid, config, audit)
    audit.update(input=str((args.boundaries or args.catalog).resolve()),
                 input_kind="boundaries" if args.boundaries else "raw_catalog",
                 eligible_catalog_events=len(events), catalog_scan_seconds=perf_counter()-started)
    if args.pilot_output:
        from verify import save_verification
        pilot = run_experiment(args, grid, config, events, sites, audit.copy(), args.pilot_output, True)
        save_verification(pilot)
    return run_experiment(args, grid, config, events, sites, audit, args.output, args.pilot)


def run_experiment(args, grid, config, events, sites, audit, output, pilot):
    started = perf_counter()
    assignments = split_events(events, config, pilot)
    rows, sources, receivers = [], [], []
    for event, split in assignments:
        for station, xyz in sorted(event.stations.items()):
            rows.append(dict(event=event.name, station=station, physical_site=sites[tuple(xyz)],
                             split=split, origin_utc=event.time, source_x_km=event.xyz[0],
                             source_y_km=event.xyz[1], source_z_km=event.xyz[2],
                             station_x_km=xyz[0], station_y_km=xyz[1], station_z_km=xyz[2]))
            sources.append(event.xyz)
            receivers.append(xyz)
    sources, receivers = np.asarray(sources), np.asarray(receivers)
    distance = np.linalg.norm(sources - receivers, axis=1)
    if np.any(distance <= 0):
        raise ValueError("Coincident event and receiver make apparent velocity undefined")
    splits = {name: np.array([row["split"] == name for row in rows])
              for name in ("training", "validation", "test")}
    train, val, test = splits.values()
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    (output / "config.yaml").write_text(yaml.safe_dump(config))
    (output / "study_area.yaml").write_text(args.grid.read_text())
    audit.update(geometry_seconds=perf_counter()-started, pilot=pilot)
    split_stats = []
    for name in ("all", *splits):
        selected = rows if name == "all" else [row for row in rows if row["split"] == name]
        split_stats.append(dict(split=name, events=len({r["event"] for r in selected}),
                                physical_sites=len({r["physical_site"] for r in selected}),
                                station_codes=len({r["station"] for r in selected}), rays=len(selected)))
    write_csv(output / "geometry_counts.csv", split_stats)
    write_csv(output / "pairs.csv.gz", rows)
    print(split_stats, flush=True)

    clock = perf_counter()
    matrix = ray_matrix(sources, receivers, grid)
    inside = np.asarray(matrix.sum(axis=1)).ravel()
    if np.any(inside > distance + 1e-8):
        raise ArithmeticError("Interior ray length exceeds total distance")
    sparse.save_npz(output / "ray_matrix.npz", matrix)
    factor = RaySVD(matrix[train], config["svd_max_active_voxels"])
    active = np.isin(np.arange(matrix.shape[1]), factor.active)
    counts = matrix[train].getnnz(axis=0).reshape(grid.shape)
    all_counts = matrix.getnnz(axis=0).reshape(grid.shape)
    lengths = np.asarray(matrix[train].sum(axis=0)).reshape(grid.shape)
    np.savez_compressed(output / "coverage.npz", train_counts=counts, all_counts=all_counts,
                        train_length_km=lengths, origin=grid.origin, spacing=grid.spacing)
    maps(output / "train_coverage.png", counts, grid, "Training ray count")
    maps(output / "all_coverage.png", all_counts, grid, "All ray count")
    write_csv(output / "singular_values.csv",
              (dict(index=i+1, sigma_km=s, sigma_relative=s/factor.s[0]) for i, s in enumerate(factor.s)))
    fig, ax = plt.subplots()
    positive = factor.s > 0
    ax.semilogy(np.arange(1, len(factor.s)+1)[positive], factor.s[positive] / factor.s[0])
    for cutoff in config["relative_svd_cutoffs"]:
        ax.axhline(cutoff, color="grey", alpha=0.25)
    ax.set(xlabel="Singular value index", ylabel=r"$\sigma_i/\sigma_1$")
    fig.savefig(output / "singular_values.png", dpi=150)
    plt.close(fig)
    times = [dict(stage="catalog_scan", seconds=audit["catalog_scan_seconds"]),
             dict(stage="geometry", seconds=audit["geometry_seconds"]),
             dict(stage="ray_matrix_svd_coverage", seconds=perf_counter()-clock)]
    audit.update(active_voxels=int(active.sum()), inactive_voxels=int((~active).sum()), rank=factor.rank,
                 effective_rank=factor.effective_rank, null_space_dimension=int(len(active)-factor.rank),
                 active_null_space_dimension=int(active.sum()-factor.rank),
                 external_rays=int((distance-inside > 1e-8).sum()))
    absolute_floor = 1 / config["reference_velocity_km_s"]
    baseline = distance * absolute_floor
    mask_all = np.ones(len(rows), dtype=bool)
    forward = Eikonal(grid, sources, receivers, config, config["eikonal_subdivisions"])
    audit.update(eikonal_shape=forward.shape, eikonal_origin_km=forward.origin.tolist(),
                 eikonal_spacing_km=forward.spacing.tolist(), unique_receiver_positions=len(forward.groups))
    (output / "audit.json").write_text(json.dumps(audit, indent=2))
    comparison, validation = [], []
    for count, truth, components in model_fields(grid, config):
        model_started = perf_counter()
        straight = baseline + matrix @ (truth - absolute_floor)
        eikonal = forward.simulate(truth.reshape(grid.shape), mask_all)
        if not np.all(np.isfinite(eikonal) & (eikonal > 0)):
            raise ArithmeticError("Nonpositive or nonfinite synthetic travel time")
        if pilot and count == 0:
            raw = forward.raw(truth.reshape(grid.shape), mask_all)
            audit["pilot_homogeneous_raw_FMM_rmse_ms"] = rmse_ms(raw-baseline)
            np.testing.assert_array_equal(eikonal, straight)
        if pilot and count == 1:
            coarse = Eikonal(grid, sources, receivers, config, max(1, config["eikonal_subdivisions"] // 2))
            audit["pilot_eikonal_coarse_vs_fine_rmse_ms"] = rmse_ms(
                coarse.simulate(truth.reshape(grid.shape), mask_all)-eikonal)
        np.savez_compressed(output / f"truth_{count:04d}.npz", slowness=truth.reshape(grid.shape),
                            gaussian_parameters=np.asarray(components).reshape(-1, 7))
        times.append(dict(stage=f"forward_{count}", seconds=perf_counter()-model_started))
        for experiment, target in (("A", straight), ("B", eikonal)):
            trial_started = perf_counter()
            prefix = f"{count:04d}_{experiment}"
            coefficients = factor.coefficients((target - baseline)[train])
            candidates = []
            for cutoff in sorted(config["relative_svd_cutoffs"], reverse=True) + [float("inf")]:
                rank, delta, resolution = factor.reconstruct(coefficients, cutoff)
                valid = bool(np.isfinite(delta).all() and (absolute_floor + delta > 0).all())
                val_error = rmse_ms(baseline[val] + matrix[val] @ delta - target[val]) if valid else None
                label = cutoff if np.isfinite(cutoff) else "reference"
                validation.append(dict(model=count, experiment=experiment, cutoff=label,
                                       retained_rank=rank, positive_model=valid, validation_rmse_ms=val_error))
                if valid:
                    candidates.append((val_error, rank, label, delta, resolution))
            validation_rmse, retained, cutoff, delta, resolution = min(candidates, key=lambda row: row[:2])
            reconstructed = absolute_floor + delta
            anomaly, errors = evaluate_model(truth, reconstructed, absolute_floor, active, config)
            prediction = baseline + matrix @ delta
            test_prediction = forward.simulate(reconstructed.reshape(grid.shape), test)
            if pilot:
                np.testing.assert_array_equal(reconstructed[~active], absolute_floor)
                np.testing.assert_allclose(resolution.sum(), retained, atol=1e-9)
            unreliable = resolution < config["resolution_diagonal_min"]
            null_fraction = np.sqrt(np.maximum(0, 1-resolution))
            np.savez_compressed(output / f"model_{prefix}.npz", **{
                key: field.reshape(grid.shape) for key, field in dict(
                    slowness=reconstructed, error=reconstructed-truth, resolution_diagonal=resolution,
                    unresolved_unit_norm_bound=null_fraction, unreliable=unreliable, anomaly=anomaly).items()})
            maps(output / f"resolution_{prefix}.png", resolution.reshape(grid.shape), grid,
                 "Resolution diagonal", limits=(0, 1))
            magnitude = max(np.max(np.abs(reconstructed-truth)), 1e-12)
            maps(output / f"error_{prefix}.png", (reconstructed-truth).reshape(grid.shape), grid,
                 "Slowness error (s/km)", "RdBu_r", (-magnitude, magnitude))
            comparison.append(dict(model=count, experiment=experiment, cutoff=cutoff, retained_rank=retained,
                                   truncated_null_dimension=len(active)-retained, **{
                                       key: split_stats[0][key] for key in ("events", "physical_sites", "rays")
                                   }, **{key: audit[key] for key in ("active_voxels", "inactive_voxels", "rank",
                                                                    "effective_rank", "null_space_dimension")},
                                   unreliable_voxels=int(unreliable.sum()),
                                   forward_B_minus_A_rmse_ms=rmse_ms(eikonal-straight),
                                   train_reference_rmse_ms=rmse_ms(baseline[train]-target[train]),
                                   train_fit_rmse_ms=rmse_ms(prediction[train]-target[train]),
                                   validation_rmse_ms=validation_rmse,
                                   test_reference_eikonal_rmse_ms=rmse_ms(baseline[test]-eikonal[test]),
                                   test_reconstruction_eikonal_rmse_ms=rmse_ms(test_prediction-eikonal[test]),
                                   test_eikonal_vs_experiment_target_rmse_ms=rmse_ms(test_prediction-target[test]),
                                   **errors))
            test_by_row = dict(zip(np.flatnonzero(test), test_prediction))
            def pair_results():
                for i, row in enumerate(rows):
                    time = datetime.fromisoformat(row["origin_utc"].replace("Z", "+00:00"))
                    heldout = test_by_row.get(i)
                    yield dict(event=row["event"], station=row["station"], split=row["split"],
                               distance_km=distance[i], inside_km=inside[i], outside_reference_s=max(0, distance[i]-inside[i])*absolute_floor,
                               synthetic_travel_s=target[i], eikonal_truth_s=eikonal[i],
                               synthetic_arrival_utc=(time+timedelta(seconds=float(target[i]))).isoformat(),
                               apparent_velocity_km_s=distance[i]/target[i], apparent_slowness_s_km=target[i]/distance[i],
                               straight_prediction_s=prediction[i], straight_residual_ms=1000*(prediction[i]-target[i]),
                               reference_s=baseline[i], test_eikonal_prediction_s=heldout,
                               test_eikonal_residual_ms=None if heldout is None else 1000*(heldout-eikonal[i]))
            write_csv(output / f"arrivals_{prefix}.csv.gz", pair_results())
            times.append(dict(stage=f"inversion_and_test_{prefix}", seconds=perf_counter()-trial_started))
            print(f"{prefix} retained={retained} validation={validation_rmse:.3f} ms "
                  f"test={comparison[-1]['test_reconstruction_eikonal_rmse_ms']:.3f} ms", flush=True)
    write_csv(output / "comparison.csv", comparison)
    write_csv(output / "validation.csv", validation)
    times.append(dict(stage="experiment_total_excluding_scan", seconds=perf_counter()-started))
    write_csv(output / "runtime.csv", times)
    audit["completed"] = True
    (output / "audit.json").write_text(json.dumps(audit, indent=2))
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--boundaries", type=Path)
    source.add_argument("--catalog", type=Path)
    parser.add_argument("--config", type=Path, default=HERE / "config.yaml")
    parser.add_argument("--grid", type=Path, default=HERE.parents[1] / "phd_configuration/config.yaml")
    parser.add_argument("--output", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--pilot", action="store_true")
    mode.add_argument("--pilot-output", type=Path, help="Run and verify a pilot before the full run")
    run(parser.parse_args())
