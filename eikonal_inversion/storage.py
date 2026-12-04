"""Atomic run state/checkpoints and self-describing HDF5 inversion results."""
from __future__ import annotations

import hashlib
import json
import logging
import os
from pathlib import Path
from typing import Any

import h5py
import numpy as np
from scipy.special import expit

from .data import Grid, Event
from .objective import Evaluation, regularization


def json_default(value: Any) -> Any:
    if isinstance(value, np.ndarray): return value.tolist()
    if isinstance(value, np.generic): return value.item()
    if isinstance(value, Path): return str(value)
    raise TypeError(type(value).__name__)


def write_json(path: Path, value: Any) -> None:
    temporary = path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, default=json_default), encoding='utf-8')
    os.replace(temporary, path)


def signature(paths: list[Path], config: dict) -> str:
    digest = hashlib.sha256(json.dumps(config, sort_keys=True).encode())
    for path in paths:
        digest.update(str(path.resolve()).encode())
        size = path.stat().st_size
        logger = logging.getLogger('arrival_inversion')
        if size >= 16*1024**2: logger.info('Fingerprinting %s (%.1f MB)', path.name, size/1024**2)
        with path.open('rb') as stream:
            for block in iter(lambda: stream.read(1024*1024), b''):
                digest.update(block)
        if size >= 16*1024**2: logger.info('Fingerprint complete: %s', path.name)
    return digest.hexdigest()


def save_checkpoint(folder: Path, a: np.ndarray, iteration: int, metrics: dict) -> None:
    temporary = folder/'checkpoint.tmp.npz'
    np.savez_compressed(temporary, a=a, iteration=iteration,
                        metrics_json=json.dumps(metrics, default=json_default))
    os.replace(temporary, folder/'checkpoint.npz')


def write_result(path: Path, grid: Grid, a: np.ndarray, events: list[Event],
                 initial: Evaluation, final: Evaluation, metadata: dict,
                 sensitivity: np.ndarray | None = None) -> None:
    """Store dense (Nx,Ny,Nz) fields, fixed geometry, all pair residuals and metrics."""
    temporary = path.with_suffix('.tmp.hd5')
    slowness = regularization(a, grid)[0]
    arrays = dict(initial_a=np.zeros(grid.shape), final_a=a,
                  initial_slowness=grid.reference, final_slowness=slowness,
                  initial_velocity=1/grid.reference, final_velocity=1/slowness,
                  voxel_depth=grid.depth, reference_slowness=grid.reference,
                  min_slowness=grid.minimum, max_slowness=grid.maximum,
                  voxel_centers=grid.centers, sigmoid=expit(a),
                  slowness_change_percent=100*(slowness/grid.reference-1),
                  velocity_change_percent=100*(grid.reference/slowness-1))
    with h5py.File(temporary, 'w') as handle:
        handle.attrs.update(format='arrival_difference_eikonal_inversion_v1',
                            axis_order='i=X north, j=Y east, k=Z up',
                            distance_unit='km', time_unit='s', velocity_unit='km/s', slowness_unit='s/km',
                            loss_arrival_unit='s^2', parameters='independent voxel a only; no neural network')
        handle.attrs['metadata_json'] = json.dumps(metadata, default=json_default)
        for key, value in arrays.items():
            handle.create_dataset('model/'+key, data=value, compression='gzip')
        handle['model'].create_dataset('origin_km', data=grid.origin)
        handle['model'].create_dataset('spacing_km', data=grid.spacing)
        if final.arrival_gradient is not None:
            handle.create_dataset('diagnostics/data_loss_gradient_a', data=final.arrival_gradient)
        if sensitivity is not None:
            dataset = handle.create_dataset('diagnostics/data_sensitivity_diag_JtWJ', data=sensitivity)
            dataset.attrs['description'] = 'Stochastic diagonal sensitivity of pair predictions wrt a; excludes all regularization.'
        _, _, _, _, spatial_grad, prior_grad = regularization(a, grid, metadata.get('distance_weighted_spatial', False))
        handle.create_dataset('diagnostics/spatial_gradient_a', data=spatial_grad)
        handle.create_dataset('diagnostics/prior_gradient_a', data=prior_grad)
        for label, evaluation in [('initial', initial), ('final', final)]:
            group = handle.require_group('metrics/'+label)
            for key, value in evaluation.metrics.items():
                if value is not None:
                    group.attrs[key] = value
        text_type = h5py.string_dtype('utf-8')
        for index, event in enumerate(events):
            group = handle.create_group('events/'+event.id)
            group.create_dataset('hypocenter_xyz_km', data=event.source)
            group.create_dataset('station_xyz_km', data=event.receivers)
            group.create_dataset('station_ids', data=event.stations, dtype=text_type)
            group.create_dataset('P_arrival_UTC', data=event.arrival_utc, dtype=text_type)
            group.create_dataset('P_arrival_relative_s', data=event.arrival_relative)
            group.create_dataset('pair_station_indices', data=np.stack((event.pair_i, event.pair_j), axis=1))
            group.create_dataset('observed_delta_t_s', data=event.observed)
            for label, evaluation in [('initial', initial), ('final', final)]:
                group.create_dataset(label+'_predicted_delta_t_s', data=evaluation.predicted[index])
                group.create_dataset(label+'_residual_s', data=evaluation.residuals[index])
    os.replace(temporary, path)


def write_history_hdf5(path: Path, history: list[dict]) -> None:
    with h5py.File(path, 'w') as handle:
        keys = sorted({key for row in history for key, value in row.items()
                       if isinstance(value, (int, float))})
        for key in keys:
            handle.create_dataset(key, data=[row.get(key, np.nan) for row in history])
