"""Entry point for the small synthetic experiments and bounded real-data pilot."""
import argparse
import csv
import json
from pathlib import Path
import resource
import time

import h5py
import numpy as np
from scipy import sparse
import yaml

from earthgreen.eikonal_data import configured_grid
from earthgreen.profiles import velocity_slowness

from .build_sparse_matrix import assemble, coverage
from .peak_extraction import pilot_events
from .svd_inversion import Inversion
from .synthetic_experiment import mathematical, physical
from .uncertainty_analysis import monte_carlo
from .validation import OBSERVATIONS, select_regularization, split_events, test_eikonal
from .visualization import singular_values, slices, validation_errors


def csv_rows(path, rows):
    if rows:
        with path.open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def store(group, fields):
    for name, value in fields.items():
        group.create_dataset(name, data=value)


def synthetic(config, output, archive):
    algebra = mathematical(config['seed'], config['max_dense_mib'])
    store(archive.create_group('mathematical'), algebra)
    singular_values(algebra['singular_values'], output/'singular_values.png')
    summary = [{key: algebra[key] for key in ('equations', 'unknowns', 'rank', 'nullity', 'rmse_s_per_km')}]
    csv_rows(output/'mathematical.csv', summary)
    results = []
    for name, result in physical(config):
        store(archive.create_group(name), result)
        for i, observation in enumerate(OBSERVATIONS):
            results.append(dict(medium=name, observation=observation, equations=result['equations'],
                                unknowns=result['unknowns'], effective_rank=result['effective_rank'][i],
                                rmse_s_per_km=result['rmse_s_per_km'][i],
                                reference_rmse_s_per_km=result['reference_rmse_s_per_km'],
                                test_rmse_s=result['test_rmse_s'][i]))
    csv_rows(output/'acoustic.csv', results)


def pilot(config, output, archive):
    grid_path = Path(config['grid_config']).expanduser()
    grid = configured_grid(grid_path)
    z = grid.origin[2] + (np.indices(grid.shape)[2].ravel()+.5)*grid.spacing[2]
    (_, _, reference), metadata = velocity_slowness(grid_path, z)
    if metadata['name'] != 'velocity_model_valianatos':
        raise ValueError('Pilot requires the configured Valianatos velocity model')
    events, accepted, rejected = pilot_events(config, grid)
    csv_rows(output/'observations.csv', accepted)
    csv_rows(output/'rejections.csv', rejected)
    train, validation, test = split_events(events, config['seed'])
    store(archive.create_group('grid'), dict(shape=grid.shape, origin_km=grid.origin,
                                           spacing_km=grid.spacing, reference=reference))
    archive.attrs['reference_profile'] = json.dumps(metadata)
    string = h5py.string_dtype()
    archive['observation_names'] = np.asarray(OBSERVATIONS, dtype=string)
    for name, selection in zip(('training', 'validation', 'test'), (train, validation, test)):
        group = archive.create_group(name)
        group['events'] = np.asarray([event.name for event in selection], dtype=string)
        group['sources_km'] = np.asarray([event.source for event in selection])
        group['stations'] = np.asarray([s for event in selection for s in event.station_ids], dtype=string)
        group['stations_km'] = np.concatenate([event.stations for event in selection])
        group['station_counts'] = [len(event.stations) for event in selection]
        group['times_s'] = np.concatenate([event.times for event in selection])
    rays, a, b = assemble(train, grid)
    _, av, bv = assemble(validation, grid)
    store(archive['training'], dict(b=b))
    sparse.save_npz(output/'ray_lengths.npz', rays)
    sparse.save_npz(output/'A.npz', a)
    metrics = coverage(rays, train)
    store(archive.create_group('coverage'), metrics)
    solver = Inversion(a, reference, config['max_dense_mib'])
    archive['singular_values'] = solver.s
    parameters, scores = select_regularization(solver, b, av, bv, config)
    csv_rows(output/'validation.csv', scores)
    models = {'reference': reference}
    summary = []
    for i, (name, (cutoff, damping)) in enumerate(zip(OBSERVATIONS, parameters)):
        group = archive.create_group(name)
        target = b[:, i:i+1]
        fit = solver.estimate(target, cutoff, damping, config['timing_sigma_s'][i])
        bounded = solver.bounded(target, damping)[:, 0]
        store(group, fit | dict(cutoff=cutoff, damping_km=damping, bounded_model=bounded))
        slowness = fit['model'][:, 0]
        if (slowness > 0).all():
            models[name] = slowness
        models[f'{name}_bounded'] = bounded
        summary.append(dict(observation=name, equations=a.shape[0], unknowns=a.shape[1],
                            training_events=len(train), validation_events=len(validation), test_events=len(test),
                            rank=fit['effective_rank'], numerical_rank=fit['numerical_rank'],
                            nullity=fit['nullity'], numerical_nullity=fit['numerical_nullity'],
                            condition=fit['condition'], outside_bounds=fit['outside_bounds'][0],
                            cutoff=cutoff, damping_km=damping, eikonal_unbounded=name in models,
                            svd_train_rmse_s=np.sqrt(np.mean((a @ slowness-target[:,0])**2)),
                            bounded_train_rmse_s=np.sqrt(np.mean((a @ bounded-target[:,0])**2)),
                            svd_workspace_mib=solver.dense_mib))
    csv_rows(output/'inversion.csv', summary)
    singular_values(solver.s, output/'singular_values.png')
    validation_errors(scores, output/'validation.png')
    mc = archive.create_group('hypocentre_uncertainty')
    monte_carlo(train, grid, reference, parameters, config, mc)
    largest = mc[f"{max(config['radii_m']):g}_m"]
    slices({name: archive[name]['model'][:, 0] for name in OBSERVATIONS}, grid, output/'slowness.png')
    slices({'Independent events': metrics['event_count'], 'Rays': metrics['ray_count'],
            'Coverage probability': largest['ray_coverage_probability'][:]}, grid, output/'coverage.png')
    slices({'Timing std (s/km)': archive['peak_envelope/timing_std'][:, 0],
            'Hypocentre std (s/km)': largest['std'][:, 2],
            'Resolution diagonal': archive['peak_envelope/resolution_diagonal'][:]},
           grid, output/'uncertainty.png')
    test_rows = test_eikonal(test, grid, models)
    csv_rows(output/'test_eikonal.csv', test_rows)
    aggregates = []
    for name in models:
        rows = [row for row in test_rows if row['model'] == name]
        count = sum(row['equations'] for row in rows)
        rmse = np.sqrt(sum(row['equations']*row['rmse_s']**2 for row in rows)/count)
        aggregates.append(dict(model=name, equations=count, rmse_s=rmse))
    csv_rows(output/'test_summary.csv', aggregates)


def main():
    directory = Path(__file__).parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['synthetic', 'pilot'])
    parser.add_argument('--config', type=Path, default=directory/'config.yaml')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    output = args.output or directory/'results'/args.mode
    output.mkdir(parents=True, exist_ok=True)
    config = yaml.safe_load(args.config.read_text())
    started = time.perf_counter()
    temp = output/'results.incomplete.h5'
    with h5py.File(temp, 'w') as archive:
        archive.attrs['configuration'] = yaml.safe_dump(config)
        (synthetic if args.mode == 'synthetic' else pilot)(config, output, archive)
        runtime = dict(elapsed_s=time.perf_counter()-started,
                       process_peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
        archive.attrs.update(runtime)
    temp.replace(output/'results.h5')
    csv_rows(output/'runtime.csv', [runtime])
    print(json.dumps(runtime))


if __name__ == '__main__':
    main()
