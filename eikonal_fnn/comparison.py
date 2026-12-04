"""Matched-data and common-regularization comparison, without editing baseline."""
from __future__ import annotations

import csv
import json

import h5py
import numpy as np

from eikonal_inversion.storage import write_json, write_result


def compare(run) -> None:
    if not run.baseline or not (run.baseline/'training/result.hd5').exists():
        raise RuntimeError('A completed direct-inversion training model is required for a paired comparison. Set baseline_run in eikonal_fnn.yaml.')
    if not (run.baseline/'training/complete.json').exists() or not (run.baseline/'optuna/complete.json').exists():
        raise RuntimeError('Baseline hyperparameter selection and final inversion must be frozen before comparison/test.')
    folder = run.folder/'comparison'; folder.mkdir(exist_ok=True)
    with h5py.File(run.baseline/'training/result.hd5') as handle:
        baseline_a = handle['model/final_a'][()]
        baseline_velocity = handle['model/final_velocity'][()]
        metadata = json.loads(handle.attrs['metadata_json'])
        metrics = handle['metrics/final'].attrs
        baseline_lambdas = (float(metrics['lambda1']), float(metrics['lambda2']))
        if not np.allclose(baseline_lambdas, run.lambdas, rtol=0, atol=0):
            raise ValueError('Primary comparison requires exactly the same regularization coefficients.')
        for name, value in [('voxel_centers', run.grid.centers), ('reference_slowness', run.grid.reference),
                            ('min_slowness', run.grid.minimum), ('max_slowness', run.grid.maximum)]:
            if not np.array_equal(handle['model/'+name][()], value):
                raise ValueError(f'Baseline physical assumptions differ: {name}')
        if metadata['source_mode'] != run.source_mode:
            raise ValueError('Baseline and FNN must use the same numerical source mode.')
    rows = []
    for dataset in ('training', 'validation', 'test'):
        existing = run.baseline/dataset/'result.hd5'
        if existing.exists():
            with h5py.File(existing) as handle:
                if set(handle['events']) != set(run.splits[dataset]):
                    raise ValueError('Baseline result events do not match FNN events.')
                for event in run.datasets[dataset]:
                    group = handle['events/'+event.id]
                    if not np.array_equal(group['observed_delta_t_s'][()], event.observed):
                        raise ValueError('Baseline observed arrival differences differ.')
                initial = dict(handle['metrics/initial'].attrs); final = dict(handle['metrics/final'].attrs)
        else:
            objective = run.objective(dataset)
            try:
                before = objective.evaluate(np.zeros(run.grid.shape), *run.lambdas, False)
                after = objective.evaluate(baseline_a, *run.lambdas, False)
            finally: objective.close()
            initial, final = before.metrics, after.metrics
            write_result(folder/f'baseline_{dataset}.hd5', run.grid, baseline_a, run.datasets[dataset], before, after,
                         dict(frozen_baseline=True, optimizer_used=False,
                              distance_weighted_spatial=run.physical['distance_weighted_spatial']))
        rows.append(row('Direct voxel inversion', 'common_regularization', dataset, initial, final,
                        run.grid.reference.size, metadata['elapsed_s']))
        for experiment in ('training', 'tuned_training') if run.config['optuna']['enabled'] else ('training',):
            path = run.folder/experiment/('result.hd5' if dataset == 'training' else f'{dataset}/result.hd5')
            with h5py.File(path) as handle:
                initial, final = dict(handle['metrics/initial'].attrs), dict(handle['metrics/final'].attrs)
                count = int(handle.attrs['trainable_parameters'])
                if experiment == 'training' and (float(final['lambda1']), float(final['lambda2'])) != run.lambdas:
                    raise ValueError('FNN primary comparison coefficients changed.')
            summary = json.loads((run.folder/experiment/'summary.json').read_text())
            rows.append(row('Coordinate FNN', 'common_regularization' if experiment == 'training' else 'independent_optuna',
                            dataset, initial, final, count, summary['metadata']['elapsed_s']))
    write_json(folder/'results.json', rows)
    with (folder/'results.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    report = dict(primary_comparison='common_regularization', secondary_comparison='independent_optuna',
                  same_event_splits=True, same_physical_assumptions=True,
                  common_lambda1=run.lambdas[0], common_lambda2=run.lambdas[1],
                  test_used_for_hyperparameter_selection=False)
    for method, experiment in {(r['method'], r['experiment']) for r in rows}:
        selected = {r['dataset']: r for r in rows if r['method'] == method and r['experiment'] == experiment}
        report[method+'/'+experiment] = dict(validation_minus_training_arrival=selected['validation']['final_arrival']-selected['training']['final_arrival'],
                                            test_minus_training_arrival=selected['test']['final_arrival']-selected['training']['final_arrival'])
    write_json(folder/'protocol.json', report)
    import matplotlib.pyplot as plt
    with h5py.File(run.folder/'training/result.hd5') as handle:
        fnn_velocity = handle['model/final_velocity'][()]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    axes[0].hist((100*(baseline_velocity*run.grid.reference-1)).ravel(), bins=35, alpha=.5, label='direct')
    axes[0].hist((100*(fnn_velocity*run.grid.reference-1)).ravel(), bins=35, alpha=.5, label='FNN')
    axes[0].set_xlabel('Velocity change from reference (%)'); axes[0].legend()
    for axis, key in zip(axes[1:], ('final_arrival', 'final_rmse_ms')):
        for method in ('Direct voxel inversion', 'Coordinate FNN'):
            selected = [r for r in rows if r['method'] == method and r['experiment'] == 'common_regularization']
            axis.plot([r['dataset'] for r in selected], [r[key] for r in selected], 'o-', label=method)
        axis.set_ylabel(key); axis.legend()
    fig.tight_layout(); fig.savefig(folder/'comparison.png', dpi=140); plt.close(fig)
    with h5py.File(folder/'velocity_comparison.hd5', 'w') as handle:
        handle.create_dataset('direct_velocity', data=baseline_velocity)
        handle.create_dataset('fnn_velocity', data=fnn_velocity)
        handle.create_dataset('fnn_minus_direct_velocity', data=fnn_velocity-baseline_velocity)
        handle.create_dataset('voxel_centers', data=run.grid.centers)
    run.mark('comparison')


def row(method: str, experiment: str, dataset: str, initial: dict, final: dict,
        parameters: int, elapsed: float) -> dict:
    return dict(method=method, experiment=experiment, dataset=dataset,
                initial_arrival=float(initial['arrival']), final_arrival=float(final['arrival']),
                initial_total=float(initial['total']), final_total=float(final['total']),
                final_spatial=float(final['spatial']), final_prior=float(final['prior']),
                initial_rmse_ms=float(initial['rmse_ms']), final_rmse_ms=float(final['rmse_ms']),
                lambda1=float(final['lambda1']), lambda2=float(final['lambda2']),
                trainable_parameters=int(parameters), fit_elapsed_s=float(elapsed),
                evaluation_elapsed_s=float(final['elapsed_s']), events=int(final['events']), pairs=int(final['pairs']))
