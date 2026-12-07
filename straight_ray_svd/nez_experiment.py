"""Evaluate shared damping and hypocentre draws on the frozen HHZ pilot cohort."""
import argparse
import csv
from dataclasses import replace
from itertools import combinations
from pathlib import Path
import resource
import time

import h5py
import numpy as np
from scipy import sparse
import yaml

from earthgreen.eikonal_data import Geometry, _json

from .build_sparse_matrix import Event, assemble
from .peak_extraction import read_archive, station_peaks
from .run_experiment import csv_rows
from .svd_inversion import Inversion
from .validation import OBSERVATIONS, test_eikonal
from .source_sensitivity import synthetic_sensitivity


LAMBDAS = (0., .1, 1., 3., 10., 30., 100.)
RADII = (50, 100, 200, 500)
SPLITS = ('training', 'validation', 'test')


def frozen_cohort(previous, config, output):
    accepted, rejected, splits = [], [], {}
    with read_archive(config['boundaries'], config['archive_wait_s']) as archive:
        root = archive['collections/boundaries/events/included']
        for name in SPLITS:
            original = previous[name]
            events, draw_indices = [], []
            offsets = np.r_[0, np.cumsum(original['station_counts'][:])]
            for index, event in enumerate(original['events'].asstr()[:]):
                section = slice(*offsets[index:index+2])
                station_ids = original['stations'].asstr()[section]
                records, positions, picks = [], [], []
                for station, position in zip(station_ids, original['stations_km'][section]):
                    try:
                        document = _json(root[f'{event}/{station}.json'])
                        if document.get('status', 'included') != 'included':
                            raise ValueError('boundaries_station_excluded')
                        times, row = station_peaks(document['data']['included'], config['component'],
                                                   config['waveforms'])
                    except (KeyError, OSError, ValueError, TypeError) as error:
                        rejected.append(dict(split=name, event=event, station=station, reason=str(error)))
                        continue
                    records.append(dict(split=name, event=event, station=station, **row))
                    positions.append(position)
                    picks.append(times)
                if len(picks) < 2:
                    rejected.extend(dict(split=name, event=event, station=row['station'],
                                         reason='fewer_than_two_usable_stations') for row in records)
                    continue
                accepted.extend(records)
                origin = picks[0][0]
                times = np.asarray([[t-origin for t in row] for row in picks])
                events.append(Event(event, original['sources_km'][index],
                                    [row['station'] for row in records], np.asarray(positions), times))
                draw_indices.append(index)
            if not events:
                raise ValueError(f'No eligible NEZ events in {name}')
            splits[name] = (events, draw_indices)
    csv_rows(output/'observations.csv', accepted)
    with (output/'rejections.csv').open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=('split', 'event', 'station', 'reason'))
        writer.writeheader()
        writer.writerows(rejected)
    return splits


def sweep(solver, b, damping=LAMBDAS):
    """One thin SVD for the entire lambda grid and all observables."""
    singular = solver.s
    keep = solver.numerical
    relative_threshold = max(solver.matrix.shape[0], len(solver.active))*np.finfo(float).eps
    threshold = relative_threshold * singular[0] if singular.size else 0.
    gain = np.zeros((len(damping), len(singular)))
    gain[:, keep] = singular[keep] / (singular[keep]**2 + np.asarray(damping)[:, None]**2)
    residual = b - (solver.matrix @ solver.reference)[:, None]
    delta = np.einsum('vr,lr,ro->lvo', solver.vt.T, gain, solver.u.T @ residual, optimize=True)
    square = solver.vt**2
    resolution = (gain*singular) @ square
    null = 1-square[keep].sum(axis=0)
    return delta, resolution, null, threshold, relative_threshold


def reference_sensitivity(nominal, moved):
    """Use one frozen slowness model and measure time shifts before inversion."""
    rows = []
    for baseline, prediction in zip(nominal, moved):
        shifts = prediction-baseline
        pairs = np.asarray(list(combinations(range(len(shifts)), 2)))
        differential = shifts[pairs[:, 0]]-shifts[pairs[:, 1]]
        rows.append((shifts, differential))
    return np.concatenate([r[0] for r in rows]), np.concatenate([r[1] for r in rows])


def uncertainty(previous, archive, train, event_indices, grid, reference, nominal_rays, config):
    parent = archive.create_group('hypocentre_uncertainty')
    rows = []
    ray_counts = np.cumsum([len(event.stations) for event in train])[:-1]
    baseline = np.split(nominal_rays @ reference, ray_counts)
    for radius in RADII:
        group = parent.create_group(f'{radius}_m')
        draws = previous[f'hypocentre_uncertainty/{radius}_m/sources_km'][:, event_indices, :]
        group['sources_km'] = draws
        deltas, columns = [], []
        abs_changes, diff_changes = [], []
        rank, thresholds = [], []
        for points in draws:
            events = [replace(event, source=point) for event, point in zip(train, points)]
            rays, matrix, b = assemble(events, grid)
            solver = Inversion(matrix, reference, config['max_dense_mib'])
            delta, _, _, threshold, _ = sweep(solver, b)
            columns.append(solver.active)
            deltas.append(delta)
            rank.append(solver.numerical.sum())
            thresholds.append(threshold)
            absolute, differential = reference_sensitivity(
                baseline, np.split(rays @ reference, ray_counts))
            abs_changes.append(absolute)
            diff_changes.append(differential)
        active = np.unique(np.concatenate(columns))
        group['voxel_indices'] = active
        group['numerical_rank'] = rank
        group['svd_absolute_threshold_km'] = thresholds
        # Unstored columns have exactly zero model correction for every draw.
        samples = np.zeros((len(draws), len(LAMBDAS), len(active), len(OBSERVATIONS)))
        for i, (indices, delta) in enumerate(zip(columns, deltas)):
            samples[i][:, np.searchsorted(active, indices), :] = delta
        group.create_dataset('delta_samples_s_per_km', data=samples, compression='gzip', shuffle=True)
        for key, values in [('std_s_per_km', samples.std(axis=0)),
                            ('mean_delta_s_per_km', samples.mean(axis=0))]:
            full = np.zeros((len(LAMBDAS), len(reference), len(OBSERVATIONS)))
            full[:, active] = values
            group.create_dataset(key, data=full, compression='gzip', shuffle=True)
        group['absolute_reference_time_changes_s'] = abs_changes
        group['pair_reference_time_changes_s'] = diff_changes
        for kind, values in [('absolute', abs_changes), ('station_pair', diff_changes)]:
            rows.append(dict(radius_m=radius, timing=kind, rms_s=np.sqrt(np.mean(np.square(values))),
                             median_abs_s=np.median(np.abs(values)), samples=np.size(values)))
    return rows


def save_splits(archive, splits):
    text = h5py.string_dtype()
    for name in SPLITS:
        events, _ = splits[name]
        group = archive.create_group(name)
        group['events'] = np.asarray([event.name for event in events], dtype=text)
        group['sources_km'] = [event.source for event in events]
        group['stations'] = np.asarray([s for event in events for s in event.station_ids], dtype=text)
        group['stations_km'] = np.concatenate([event.stations for event in events])
        group['station_counts'] = [len(event.station_ids) for event in events]
        group['times_s'] = np.concatenate([event.times for event in events])


def pilot(previous, archive, config, output):
    from .build_sparse_matrix import coverage

    grid = Geometry(tuple(previous['grid/shape'][:]), previous['grid/origin_km'][:],
                    previous['grid/spacing_km'][:], {}, {})
    reference = previous['grid/reference'][:]
    previous.copy('grid', archive)
    archive['lambdas_km'] = LAMBDAS
    archive['observation_names'] = np.asarray(OBSERVATIONS, dtype=h5py.string_dtype())
    splits = frozen_cohort(previous, config, output)
    save_splits(archive, splits)
    train, event_indices = splits['training']
    rays, matrix, b = assemble(train, grid)
    _, validation_matrix, validation_times = assemble(splits['validation'][0], grid)
    sparse.save_npz(output/'A.npz', matrix)
    sparse.save_npz(output/'ray_lengths.npz', rays)
    archive['training/b'] = b
    archive['event_count'] = coverage(rays, train)['event_count']
    solver = Inversion(matrix, reference, config['max_dense_mib'])
    archive['singular_values_km'] = solver.s
    delta, resolution, null, threshold, relative_threshold = sweep(solver, b)
    archive.attrs.update(svd_absolute_threshold_km=threshold, svd_relative_threshold=relative_threshold,
                         svd_threshold_rule='sigma > eps(float64) * max(rows, active_columns) * sigma_max',
                         numerical_rank=int(solver.numerical.sum()), unknowns=len(reference), equations=len(b))
    estimates = np.broadcast_to(reference[None, :, None], (len(LAMBDAS), len(reference), len(OBSERVATIONS))).copy()
    estimates[:, solver.active] += delta
    full_resolution = np.zeros((len(LAMBDAS), len(reference)))
    full_resolution[:, solver.active] = resolution
    full_null = np.ones(len(reference))
    full_null[solver.active] = null
    group = archive.create_group('inversion')
    group['estimated_s_per_km'] = estimates
    group['relative_change'] = (estimates-reference[None, :, None])/reference[None, :, None]
    group['resolution_diagonal'] = full_resolution
    group['null_space_diagonal'] = full_null
    group['active_voxel_indices'] = solver.active
    csv_rows(output/'reference_ray_timing_sensitivity.csv',
             uncertainty(previous, archive, train, event_indices, grid, reference, rays, config))
    evaluations = []
    models = {'reference': reference}
    for i, damping in enumerate(LAMBDAS):
        model = estimates[i]
        for j, method in enumerate(OBSERVATIONS):
            name = f'{method}_lambda_{damping:g}'
            physical = bool(np.all(model[:, j] > 0))
            if physical:
                models[name] = model[:, j]
            evaluations.append(dict(model=name, method=method, lambda_km=damping,
                                    train_rmse_s=np.sqrt(np.mean((matrix @ model[:, j]-b[:, j])**2)),
                                    validation_rmse_s=np.sqrt(np.mean((validation_matrix @ model[:, j]
                                                                      -validation_times[:, j])**2)),
                                    resolution_trace=full_resolution[i].sum(),
                                    relative_change_rms_active=np.sqrt(np.mean(group['relative_change'][i, solver.active, j]**2)),
                                    outside_20_percent=int(np.count_nonzero(abs(model[:, j]-reference)>.2*reference)),
                                    nonpositive_voxels=int(np.count_nonzero(model[:, j] <= 0))))
    csv_rows(output/'inversions.csv', evaluations)
    voxel_export(archive, output, grid)
    rows = test_eikonal(splits['test'][0], grid, models)
    csv_rows(output/'test_eikonal.csv', rows)
    results = []
    for name in models:
        own = [row for row in rows if row['model'] == name]
        count = sum(row['equations'] for row in own)
        results.append(dict(model=name, equations=count,
                            rmse_s=np.sqrt(sum(row['equations']*row['rmse_s']**2 for row in own)/count)))
    csv_rows(output/'test_summary.csv', results)


def voxel_export(archive, output, grid):
    import gzip

    with gzip.open(output/'voxels.csv.gz', 'wt', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['voxel_id', 'i', 'j', 'k', 'x_km', 'y_km', 'z_km', 'events', 'method', 'lambda_km',
                         'reference_s_per_km', 'estimate_s_per_km', 'relative_change', 'resolution_diagonal',
                         'null_space_diagonal', *(f'hypocentre_std_{r}m_s_per_km' for r in RADII)])
        reference, counts = archive['grid/reference'][:], archive['event_count'][:]
        indices = np.indices(grid.shape).reshape(3, -1).T
        centers = grid.origin+(indices+.5)*grid.spacing
        group = archive['inversion']
        null = group['null_space_diagonal'][:]
        for i, damping in enumerate(LAMBDAS):
            model, change = group['estimated_s_per_km'][i], group['relative_change'][i]
            resolution = group['resolution_diagonal'][i]
            stds = [archive[f'hypocentre_uncertainty/{r}_m/std_s_per_km'][i] for r in RADII]
            for j, method in enumerate(OBSERVATIONS):
                for v in range(len(reference)):
                    writer.writerow([v, *indices[v], *centers[v], counts[v], method, damping, reference[v],
                                     model[v,j], change[v,j], resolution[v], null[v], *(std[v,j] for std in stds)])


def summarize(output):
    from .visualization import nez_sensitivity_plots

    rows = []
    with h5py.File(output/'results.h5', 'r') as archive:
        active = archive['inversion/active_voxel_indices'][:]
        for radius in RADII:
            group = archive[f'hypocentre_uncertainty/{radius}_m']
            # Compare the same nominally active voxels at every damping and radius.
            deviations = group['std_s_per_km'][:, active, :]
            for i, damping in enumerate(LAMBDAS):
                for j, method in enumerate(OBSERVATIONS):
                    std = deviations[i, :, j]
                    rows.append(dict(radius_m=radius, lambda_km=damping, method=method,
                                     nominal_active_voxels=len(active),
                                     rms_std_s_per_km=np.sqrt(np.mean(std**2)),
                                     median_std_s_per_km=np.median(std), max_std_s_per_km=std.max()))
    csv_rows(output/'model_stability.csv', rows)
    with (output/'synthetic_source_sensitivity.csv').open() as stream:
        synthetic = list(csv.DictReader(stream))
    nez_sensitivity_plots(output, rows, synthetic)


def main():
    directory = Path(__file__).parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=directory/'config.yaml')
    parser.add_argument('--previous', type=Path, default=directory/'results/pilot/results.h5')
    parser.add_argument('--output', type=Path, default=directory/'results/nez_pilot')
    args = parser.parse_args()
    if (args.output/'results.h5').exists():
        parser.error('Output already contains a completed experiment. Choose a new --output.')
    args.output.mkdir(parents=True, exist_ok=True)
    config = yaml.safe_load(args.config.read_text())
    config.update(component='NEZ', damping_km=list(LAMBDAS), radii_m=list(RADII))
    start = time.perf_counter()
    temp = args.output/'results.incomplete.h5'
    with h5py.File(args.previous, 'r') as previous, h5py.File(temp, 'w') as archive:
        archive.attrs['previous_pilot'] = str(args.previous.resolve())
        archive.attrs['configuration'] = yaml.safe_dump(config)
        csv_rows(args.output/'synthetic_source_sensitivity.csv',
                 synthetic_sensitivity(config['seed'], archive.create_group('synthetic_source_sensitivity')))
        pilot(previous, archive, config, args.output)
        runtime = dict(elapsed_s=time.perf_counter()-start,
                       peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
        archive.attrs.update(runtime)
    temp.replace(args.output/'results.h5')
    csv_rows(args.output/'runtime.csv', [runtime])
    summarize(args.output)
    print(runtime)


if __name__ == '__main__':
    main()
