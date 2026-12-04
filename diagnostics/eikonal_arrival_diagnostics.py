"""Read-only arrival diagnostics; full Eikonal checks refuse an active run.

Default: inspect saved losses and 20 representative validation input events.
--full: after the inversion is idle, recompute validation predictions and run
homogeneous/refinement tests. No optimizer, FNN, origin time or test set is used.
All outputs are written to a separate diagnostic directory, never to the run.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime
import csv
import fcntl
import html
import json
import math
import os
from pathlib import Path
import sqlite3
import sys
import tempfile
from types import SimpleNamespace

os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import h5py
import numpy as np
import yaml

from eikonal_inversion.config import load_config
from eikonal_inversion.data import Grid, document, read_arrivals


def write_json(path: Path, value) -> None:
    def convert(item):
        if isinstance(item, np.ndarray): return item.tolist()
        if isinstance(item, np.generic): return item.item()
        if isinstance(item, Path): return str(item)
        raise TypeError(type(item).__name__)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, default=convert)+'\n', encoding='utf-8')


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows: return
    keys = list(dict.fromkeys(key for row in rows for key in row))
    with path.open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.DictWriter(stream, fieldnames=keys); writer.writeheader(); writer.writerows(rows)


def choose_trial(run: Path, requested: int | None = None) -> tuple[int, dict]:
    """Pin a completed trial using a read-only SQLite connection."""
    connection = sqlite3.connect('file:'+str(run/'optuna/study.sqlite3')+'?mode=ro', uri=True)
    try:
        query = ("SELECT t.number,v.value FROM trials t JOIN trial_values v ON t.trial_id=v.trial_id "
                 "WHERE t.state='COMPLETE'")
        rows = connection.execute(query+' ORDER BY v.value').fetchall()
        if not rows: raise ValueError('No completed Optuna trial is available.')
        number = rows[0][0] if requested is None else requested
        if number not in {row[0] for row in rows}: raise ValueError('Only completed trials may be diagnosed.')
        states = connection.execute('SELECT number,state FROM trials ORDER BY number').fetchall()
        return number, dict(snapshot=datetime.now().isoformat(), best_at_snapshot=rows[0][0],
                            selected_trial=number, trials=[dict(trial=n, state=s) for n, s in states])
    finally: connection.close()


@contextmanager
def idle_guard(run: Path, preprocessing: Path):
    """Never perform fresh solves while this or a neighboring inversion is active.

    Shared advisory locks are held for the diagnostics so the selected existing
    run cannot be resumed concurrently. Files are opened read-only, not changed.
    """
    locks = []
    candidates = {run/'.lock'}
    parent = preprocessing/'output'
    if parent.exists():
        for pattern in ('EIKONAL_INVERSION_*/.lock', 'EIKONAL_FNN_*/.lock'):
            candidates.update(parent.glob(pattern))
    try:
        for path in sorted(candidates):
            if not path.exists(): continue
            stream = path.open('rb')
            try: fcntl.flock(stream, fcntl.LOCK_SH | fcntl.LOCK_NB)
            except BlockingIOError:
                stream.close()
                raise RuntimeError(f'Full diagnostics deferred: inversion is active at {path.parent}. '
                                   'No Eikonal solve was started. Run this command after inversion finishes.') from None
            locks.append(stream)
        yield
    finally:
        for stream in reversed(locks):
            fcntl.flock(stream, fcntl.LOCK_UN); stream.close()


def grid_from_result(path: Path) -> tuple[Grid, np.ndarray]:
    with h5py.File(path, 'r') as handle:
        model = handle['model']
        grid = Grid(model['voxel_centers'][()], model['origin_km'][()], model['spacing_km'][()],
                    model['voxel_depth'][()], model['reference_slowness'][()],
                    model['min_slowness'][()], model['max_slowness'][()])
        return grid, model['final_a'][()]


def event_document(handle, eid: str):
    for status, events in handle['collections/boundaries/events'].items():
        if eid in events:
            group = events[eid]
            value = document(group['event.json'])['data']
            return status, group, value.get(status, next(iter(value.values())))
    raise ValueError(f'Validation event missing in boundaries: {eid}')


def spatial_sample(metadata: list[dict], count: int, extent: np.ndarray) -> list[dict]:
    """Deterministic spatial coverage without choosing events by their loss."""
    ordered = sorted(metadata, key=lambda row: row['event_id'])
    if len(ordered) <= count: return ordered
    xyz = np.asarray([row['cart'] for row in ordered])/extent
    selected = [int(np.argmax(np.sum((xyz-xyz.mean(0))**2, axis=1)))]
    distance = np.sum((xyz-xyz[selected[0]])**2, axis=1)
    while len(selected) < count:
        distance[selected] = -1
        index = int(np.argmax(distance)); selected.append(index)
        distance = np.minimum(distance, np.sum((xyz-xyz[index])**2, axis=1))
    return [ordered[index] for index in selected]


def utc(value: str) -> datetime:
    parsed = datetime.fromisoformat(value.replace('Z', '+00:00'))
    if parsed.utcoffset() is None or parsed.utcoffset().total_seconds() != 0:
        raise ValueError('P pick must have explicit UTC reference.')
    return parsed


def geo_to_saved_xyz(geo, preprocessing_config: dict) -> np.ndarray:
    """Independently reproduce the inspected saved preprocessing transform."""
    corner = preprocessing_config['STUDY_AREA']['corners']['bottom_SW']
    lat0, lon0, depth0 = corner['geo']; origin = np.asarray(corner['local'])
    lat, lon, depth = geo
    return origin+np.array([6371*np.cos(np.deg2rad(lat0))*np.deg2rad(lon-lon0),
                           6371*np.deg2rad(lat-lat0), depth0-depth])


def input_sample(preprocessing: Path, validation_ids: list[str], grid: Grid, count: int) -> dict:
    """Lightweight metadata audit; no Eikonal solve and no training/test pick reads."""
    config = yaml.safe_load((preprocessing/'config.yaml').read_text())
    events, stations, observed_pairs = [], [], []
    with h5py.File(preprocessing/'boundaries.hd5', 'r') as handle:
        metadata = []
        for eid in validation_ids:
            status, _, value = event_document(handle, eid)
            metadata.append(dict(event_id=eid, status=status, cart=value['cart'], geo=value['geo']))
        hypocenter_checks = dict(events_checked=len(metadata),
            max_xyz_reconstruction_error_km=max(float(np.linalg.norm(geo_to_saved_xyz(row['geo'],config)-row['cart'])) for row in metadata),
            max_depth_reconstruction_error_km=max(abs(config['STUDY_AREA']['corners']['bottom_SW']['geo'][2]
                -(row['cart'][2]-grid.origin[2])-row['geo'][2]) for row in metadata))
        selected = spatial_sample(metadata, count, grid.spacing*np.asarray(grid.shape))
        for row in selected:
            eid = row['event_id']; status, group, value = event_document(handle, eid)
            expected = geo_to_saved_xyz(value['geo'], config)
            depth = config['STUDY_AREA']['corners']['bottom_SW']['geo'][2]-(value['cart'][2]-grid.origin[2])
            event_row = dict(event_id=eid, x_east_km=value['cart'][0], y_north_km=value['cart'][1], z_up_km=value['cart'][2],
                             latitude=value['geo'][0], longitude=value['geo'][1], catalog_depth_km=value['geo'][2],
                             depth_from_local_z_km=depth, xyz_reconstruction_error_km=float(np.linalg.norm(expected-value['cart'])),
                             catalog_location_uncertainty='not present in this boundaries event record')
            accepted = {}
            for name, dataset in group.items():
                if name == 'event.json': continue
                doc = document(dataset)
                if doc.get('type') != 'station': continue
                data = doc['data']; station = data.get(status, next(iter(data.values())))
                pick = station.get('station_p_arrival', {})
                if pick.get('reliable') is not True or not grid.contains(station.get('cart', [])): continue
                timestamp = utc(pick['time']); sid = station['station']
                if sid in accepted:
                    raise ValueError('Duplicate station in representative event; use full reader audit before interpretation.')
                channel_p, channel_s = [], []
                missing_p = missing_s = 0
                for channel in station.get('channels', {}).values():
                    if not isinstance(channel, dict): continue
                    for phase, values in [('p_arrival',channel_p),('s_arrival',channel_s)]:
                        pick_data = channel.get(phase)
                        try:
                            if not isinstance(pick_data, dict) or not pick_data.get('time'):
                                raise ValueError('Missing phase metadata')
                            values.append(utc(pick_data['time']))
                        except (ValueError,TypeError,AttributeError):
                            if phase=='p_arrival': missing_p += 1
                            else: missing_s += 1
                expected_xyz = geo_to_saved_xyz(station['geo'], config)
                item = dict(event_id=eid, station=sid, x_east_km=station['cart'][0], y_north_km=station['cart'][1], z_up_km=station['cart'][2],
                            latitude=station['geo'][0], longitude=station['geo'][1], elevation_depth_km=station['geo'][2],
                            P_arrival_UTC=pick['time'], reliable=pick['reliable'], pick_rule=pick.get('rule'),
                            channel_P_count=len(channel_p), channel_S_count=len(channel_s),
                            missing_or_invalid_channel_P=missing_p, missing_or_invalid_channel_S=missing_s,
                            station_pick_minus_earliest_channel_P_s=(timestamp-min(channel_p)).total_seconds() if channel_p else None,
                            P_to_earliest_channel_S_s=(min(channel_s)-timestamp).total_seconds() if channel_s else None,
                            xyz_reconstruction_error_km=float(np.linalg.norm(expected_xyz-station['cart'])))
                stations.append(item); accepted[sid] = (timestamp, np.array(station['cart']))
            names = sorted(accepted)
            event_row['accepted_stations'] = len(names); event_row['pairs'] = len(names)*(len(names)-1)//2
            events.append(event_row)
            for i, sid1 in enumerate(names):
                for sid2 in names[i+1:]:
                    dt = (accepted[sid1][0]-accepted[sid2][0]).total_seconds()
                    distance = float(np.linalg.norm(accepted[sid1][1]-accepted[sid2][1]))
                    physical_bound = distance*float(grid.maximum.max())
                    observed_pairs.append(dict(event_id=eid, station1=sid1, station2=sid2,
                                               observed_delta_t_s=dt, station_separation_km=distance,
                                               continuous_Eikonal_max_abs_delta_bound_s=physical_bound,
                                               excess_over_physical_bound_s=max(0., abs(dt)-physical_bound),
                                               exactly_colocated=bool(distance == 0)))
    return dict(events=events, stations=stations, observed_pairs=observed_pairs,
                all_validation_hypocenter_checks=hypocenter_checks,
                sampling='Farthest-point coverage in normalized study-area XYZ; no loss-based selection.',
                origin_time_used=False, axes='X east, Y north, Z up',
                physical_bound_note='Continuous isotropic Eikonal bound; numerical discretization can violate it slightly. It is not a rigorous bound on the discrete solver loss.')


def weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    order = np.argsort(values)
    return float(values[order[np.searchsorted(np.cumsum(weights[order]), .5*weights.sum())]])


def residual_statistics(residuals: list[np.ndarray], weighting: str) -> dict:
    flat = np.concatenate(residuals)
    weights = (np.concatenate([np.full(len(row), 1/(len(residuals)*len(row))) for row in residuals])
               if weighting == 'events' else np.full(len(flat), 1/len(flat)))
    absolute = np.abs(flat)
    mse = float(weights @ (flat*flat))
    return dict(events=len(residuals), pairs=len(flat), weighting=weighting, MSE_s2=mse, RMSE_s=math.sqrt(mse),
                MAE_s=float(weights @ absolute), median_absolute_error_s=weighted_median(absolute, weights),
                maximum_absolute_error_s=float(absolute.max()),
                pair_unweighted=dict(MSE_s2=float(np.mean(flat**2)), RMSE_s=float(np.sqrt(np.mean(flat**2))),
                                     MAE_s=float(absolute.mean()), median_absolute_error_s=float(np.median(absolute))),
                pair_percent_above={str(threshold):100*float(np.mean(absolute > threshold)) for threshold in (.5, 1., 2.)},
                objective_weighted_percent_above={str(threshold):100*float(weights @ (absolute > threshold)) for threshold in (.5, 1., 2.)})


def feasibility_report(pairs: list[dict], validation_count: int) -> dict:
    """Data-only continuous-Eikonal bound; not a bound on finite-grid artifacts."""
    counts = {}
    for row in pairs: counts[row['event_id']] = counts.get(row['event_id'], 0)+1
    rows = []
    for row in pairs:
        value = dict(row)
        value['partial_whole_validation_physical_MSE_bound_s2'] = float(row['excess_over_physical_bound_s'])**2/(validation_count*counts[row['event_id']])
        rows.append(value)
    violations = [row for row in rows if float(row['excess_over_physical_bound_s']) > 0]
    return dict(events_checked=len(counts), pairs_checked=len(rows), violating_pairs=len(violations),
                violating_pair_percent=100*len(violations)/len(rows) if rows else 0.,
                partial_whole_validation_continuous_MSE_lower_bound_s2=sum(row['partial_whole_validation_physical_MSE_bound_s2'] for row in rows),
                top_incompatibilities=sorted(violations,key=lambda row:float(row['excess_over_physical_bound_s']),reverse=True)[:20],
                formula='abs(T(h,s1)-T(h,s2)) <= S_max_global * distance(s1,s2)',
                assumptions='Continuous isotropic positive slowness bounded by saved S_max, convex rectangular domain, same event and common clock; bound is independent of hypocenter.',
                limitation='Not an exact lower bound on the finite-grid numerical objective. Small violations can be numerical. A spatial sample is not a prevalence estimate for all validation events.')


def model_audit(grid: Grid, result: Path, config: dict, preprocessing_config: dict) -> dict:
    selected = preprocessing_config[config['reference_velocity_model']]
    edges = np.asarray(selected['depth_bin_edges_km']); vp = np.asarray(selected['Vp'])
    expected = 1/vp[np.minimum(np.searchsorted(edges[1:], grid.depth, side='right'), len(vp)-1)]
    with h5py.File(result, 'r') as handle:
        initial = handle['model/initial_slowness'][()]; initial_a = handle['model/initial_a'][()]
        final_sigmoid = handle['model/sigmoid'][()]
        actual_initial_velocity = handle['model/initial_velocity'][()]
        final_a = handle['model/final_a'][()]
    reconstructed = grid.minimum+(grid.maximum-grid.minimum)*.5
    corners = preprocessing_config['STUDY_AREA']['corners']
    return dict(reference_model=config['reference_velocity_model'], grid_shape=list(grid.shape),
                voxel_spacing_km=grid.spacing, physical_depth_range_km=[grid.depth.min(), grid.depth.max()],
                velocity_profile=selected,
                max_reference_slowness_error_s_km=float(np.max(np.abs(grid.reference-expected))),
                max_saved_initial_error_s_km=float(np.max(np.abs(initial-expected))),
                max_sigmoid_zero_error_s_km=float(np.max(np.abs(reconstructed-expected))),
                max_saved_initial_velocity_error_km_s=float(np.max(np.abs(actual_initial_velocity-1/expected))),
                initial_a_all_zero=bool(np.all(initial_a == 0)),
                best_near_sigmoid_bound_percent=100*float(np.mean((final_sigmoid < .01) | (final_sigmoid > .99))),
                best_max_abs_a=float(np.max(np.abs(final_a))),
                best_sigmoid_exact_zero_voxels=int(np.sum(final_sigmoid==0)),
                best_sigmoid_exact_one_voxels=int(np.sum(final_sigmoid==1)),
                axes_from_saved_corners='X east (SW->SE), Y north (SW->NW), Z up',
                x_axis_geo_delta=(np.asarray(corners['top_SE']['geo'])-corners['top_SW']['geo']).tolist(),
                y_axis_geo_delta=(np.asarray(corners['top_NW']['geo'])-corners['top_SW']['geo']).tolist(),
                output_axis_label_issue='Some existing outputs/docstrings say X north/Y east; actual stored coordinates and preprocessing transform use X east/Y north. No data or labels have been modified.',
                units=dict(distance='km', velocity='km/s', slowness='s/km', time='s', arrival_loss='s^2'),
                caveat='Matching voxel-center values does not remove discretization/interpolation smoothing of the layered profile.')


def loss_comparison(summary: dict) -> list[dict]:
    result = []
    for dataset, initial, final in [('training', summary['initial'], summary['final']),
                                     ('validation', summary['metadata']['initial_validation'], summary['metadata']['final_validation'])]:
        before, after = initial['arrival'], final['arrival']
        result.append(dict(dataset=dataset, initial_MSE_s2=before, best_trial_MSE_s2=after,
                           initial_RMSE_s=math.sqrt(before), best_trial_RMSE_s=math.sqrt(after),
                           reduction_percent=100*(before-after)/before,
                           events=final['events'], pairs=final['pairs']))
    return result


def filtered_events(preprocessing: Path, ids: list[str], grid: Grid, config: dict):
    """Reuse the unchanged reader via temporary read-only external HDF5 links."""
    with tempfile.TemporaryDirectory(prefix='eikonal-diagnostic-inputs-') as temporary:
        temp = Path(temporary)
        with h5py.File(preprocessing/'boundaries.hd5', 'r') as source, h5py.File(temp/'boundaries.hd5', 'w') as destination:
            for eid in ids:
                status, _, _ = event_document(source, eid)
                group = destination.require_group('collections/boundaries/events/'+status)
                group[eid] = h5py.ExternalLink(str(preprocessing/'boundaries.hd5'), 'collections/boundaries/events/'+status+'/'+eid)
        events, audit = read_arrivals(temp, grid, config['max_pick_spread_seconds'])
    if {event.id for event in events} != set(ids): raise ValueError('Validation memberships changed or observations became invalid.')
    return events, audit


def travel_times(grid: Grid, slowness: np.ndarray, events, refinement: int, device: str):
    from eikonal_inversion.solver import Solver
    solver = Solver(grid.shape, grid.origin, grid.spacing, refinement, device)
    result = []
    for index, event in enumerate(events):
        tape = solver.solve(slowness, event.source)
        result.append(solver.sample(tape, event.receivers, event.source))
        if index % 20 == 0 or index+1 == len(events):
            print(f'Diagnostic forward: {index+1}/{len(events)}, refinement={refinement}, device={device}', flush=True)
    return result


def pair_tables(events, times, model: str, weighting: str):
    rows, event_rows, residuals = [], [], []
    total_pairs = sum(event.n_pairs for event in events)
    for event, station_times in zip(events, times):
        predicted = station_times[event.pair_i]-station_times[event.pair_j]
        errors = event.observed-predicted
        residuals.append(errors)
        weight = 1/(len(events)*event.n_pairs) if weighting == 'events' else 1/total_pairs
        event_rows.append(dict(model=model, event_id=event.id, stations=len(event.stations), pairs=event.n_pairs,
                               event_MSE_s2=float(np.mean(errors**2)), event_MAE_s=float(np.mean(np.abs(errors))),
                               contribution_to_objective_s2=float(weight*np.sum(errors**2))))
        for k, (i, j) in enumerate(zip(event.pair_i, event.pair_j)):
            rows.append(dict(model=model, event_id=event.id, station1=event.stations[i], station2=event.stations[j],
                             observed_delta_t_s=float(event.observed[k]), predicted_delta_t_s=float(predicted[k]),
                             residual_s=float(errors[k]), squared_residual_s2=float(errors[k]**2),
                             observation_weight=weight, contribution_to_objective_s2=float(weight*errors[k]**2),
                             station_separation_km=float(np.linalg.norm(event.receivers[i]-event.receivers[j]))))
    return rows, event_rows, residuals


def homogeneous_checks(grid: Grid, events, velocity: float, refinements: list[int], device: str, output: Path) -> dict:
    from eikonal_inversion.solver import Solver, interpolation
    station_rows, pair_rows, source_rows, affine_checks = [], [], [], []
    slow = np.full(grid.shape, 1/velocity)
    # Interpolation-only tests use an exact affine field and an analytic distance field.
    for refinement in refinements:
        solver = Solver(grid.shape, grid.origin, grid.spacing, refinement, device)
        interpolation_solver = Solver(grid.shape, grid.origin, grid.spacing, refinement, 'cpu')
        xyz = np.stack(np.meshgrid(*[grid.origin[d]+np.arange(solver.shape[d])*solver.spacing[d]
                                     for d in range(3)], indexing='ij'), -1)
        affine = 1.+.13*xyz[..., 0]-.07*xyz[..., 1]+.09*xyz[..., 2]
        for event in events:
            tape = solver.solve(slow, event.source)
            numeric = solver.sample(tape, event.receivers, event.source)
            exact = np.linalg.norm(event.receivers-event.source, axis=1)/velocity
            analytic_field = np.linalg.norm(xyz-event.source, axis=-1)/velocity
            interpolation_only = interpolation_solver.sample(SimpleNamespace(times=analytic_field), event.receivers, event.source)
            sampled_affine = interpolation_solver.sample(SimpleNamespace(times=affine), event.receivers, event.source)
            affine_truth = 1.+.13*event.receivers[:, 0]-.07*event.receivers[:, 1]+.09*event.receivers[:, 2]
            not_source = np.any(event.receivers != event.source, axis=1)
            affine_checks.extend(np.abs(sampled_affine[not_source]-affine_truth[not_source]).tolist())
            field = tape.times.detach().cpu().numpy() if device == 'gpu' else tape.times
            ids, weights = interpolation((event.source-grid.origin)/solver.spacing, solver.shape)
            interpolated_source = float(field.ravel()[ids] @ weights)
            seed_exact = np.linalg.norm(xyz.reshape(-1, 3)[ids]-event.source, axis=1)/velocity
            near = event.source.copy()
            axis = int(np.argmax(grid.origin+np.asarray(grid.shape)*grid.spacing-event.source))
            near[axis] += min(.001, .5*(grid.origin[axis]+grid.shape[axis]*grid.spacing[axis]-near[axis]))
            near_time = float(solver.sample(tape, near[None], event.source)[0])
            source_rows.append(dict(event_id=event.id, refinement=refinement,
                                    virtual_source_T_s=float(solver.sample(tape, event.source[None], event.source)[0]),
                                    interpolated_field_at_source_s=interpolated_source,
                                    homogeneous_seed_max_error_s=float(np.max(np.abs(field.ravel()[ids]-seed_exact))),
                                    near_source_distance_km=float(np.linalg.norm(near-event.source)),
                                    near_source_T_s=near_time, near_source_analytic_T_s=float(np.linalg.norm(near-event.source)/velocity)))
            for index, sid in enumerate(event.stations):
                station_rows.append(dict(event_id=event.id, station=sid, refinement=refinement,
                                         velocity_km_s=velocity, numerical_T_s=float(numeric[index]), analytic_T_s=float(exact[index]),
                                         numerical_error_s=float(numeric[index]-exact[index]),
                                         interpolation_only_error_s=float(interpolation_only[index]-exact[index])))
            errors = ((numeric[event.pair_i]-numeric[event.pair_j])-(exact[event.pair_i]-exact[event.pair_j]))
            for k, (i, j) in enumerate(zip(event.pair_i, event.pair_j)):
                pair_rows.append(dict(event_id=event.id, station1=event.stations[i], station2=event.stations[j],
                                      refinement=refinement, numerical_delta_error_s=float(errors[k])))
    write_csv(output/'homogeneous_station_errors.csv', station_rows)
    write_csv(output/'homogeneous_pair_errors.csv', pair_rows)
    write_csv(output/'source_initialization.csv', source_rows)
    return dict(velocity_km_s=velocity, maximum_affine_interpolation_error_s=max(affine_checks, default=0.),
                per_refinement={str(level):dict(station_RMSE_s=float(np.sqrt(np.mean([r['numerical_error_s']**2 for r in station_rows if r['refinement'] == level]))),
                                               pair_delta_RMSE_s=float(np.sqrt(np.mean([r['numerical_delta_error_s']**2 for r in pair_rows if r['refinement'] == level])))) for level in refinements},
                interpretation='Virtual source sampling is exactly zero, but trilinear interpolation of the vertex field at an off-grid source need not be zero. Seed quadrature/interpolation are finite-grid approximations; source_initialization.csv quantifies near-source error.')


def html_table(rows: list[dict]) -> str:
    if not rows: return '<p>Not calculated.</p>'
    keys = list(dict.fromkeys(k for row in rows for k in row))
    result = '<table><thead><tr>'+''.join('<th>'+html.escape(k)+'</th>' for k in keys)+'</tr></thead><tbody>'
    for row in rows:
        result += '<tr>'+''.join('<td>'+html.escape(str(row.get(k, '')))+'</td>' for k in keys)+'</tr>'
    return result+'</tbody></table>'


def report_html(output: Path, report: dict, sample: dict, station_rows=None, pair_rows=None) -> None:
    body = '<h1>Eikonal arrival diagnostics — no FNN</h1>'
    body += '<p>Status: '+html.escape(report['status'])+'</p><h2>Initial versus completed best trial</h2>'+html_table(report['loss_comparison'])
    body += '<h2>Implementation and model checks</h2><pre>'+html.escape(json.dumps(report['implementation_checks'], indent=2, ensure_ascii=False))+'</pre>'
    body += '<h2>Reference model</h2><pre>'+html.escape(json.dumps(report['model_audit'], indent=2, default=lambda x:x.tolist() if isinstance(x,np.ndarray) else str(x), ensure_ascii=False))+'</pre>'
    body += '<h2>Validation statistics</h2><pre>'+html.escape(json.dumps(report.get('validation_statistics', {'status':'Deferred: requires fresh forward solves after Optuna is idle.'}), indent=2))+'</pre>'
    body += '<h2>Observed-pick physical compatibility (representative sample only)</h2><pre>'+html.escape(json.dumps(report.get('sample_physical_feasibility',{}),indent=2))+'</pre>'
    body += '<h2>Representative validation events (spatial selection)</h2>'+html_table(sample['events'])
    for event in sample['events']:
        eid = event['event_id']; body += '<details><summary>'+html.escape(eid)+'</summary>'
        body += '<h3>Stations: observed UTC P arrivals and source-relative theoretical travel times</h3>'
        body += '<p>UTC picks and source-relative travel times use different zeros; only their station-pair differences are compared.</p>'
        body += html_table([row for row in (station_rows or sample['stations']) if row['event_id'] == eid])
        body += '<h3>Station pairs</h3>'+html_table([row for row in (pair_rows or sample['observed_pairs']) if row['event_id'] == eid])+'</details>'
    body += '<h2>Evidence and limitations</h2><pre>'+html.escape(json.dumps(report['conclusions'], indent=2, ensure_ascii=False))+'</pre>'
    text = '<!doctype html><meta charset="utf-8"><title>Eikonal diagnostics</title><style>body{font:15px system-ui;margin:28px;max-width:1600px}table{border-collapse:collapse;display:block;overflow:auto;margin:15px 0}td,th{border:1px solid #ccc;padding:6px;white-space:nowrap}th{background:#e8eef4}pre{white-space:pre-wrap}details{margin:18px 0}</style>'+body
    (output/'report.html').write_text(text, encoding='utf-8')


def prepare(run: Path, trial: int, output: Path, snapshot: dict, count: int) -> tuple:
    folder = run/'optuna'/f'trial_{trial:04d}'; summary_path = folder/'summary.json'; result = folder/'result.hd5'
    summary = json.loads(summary_path.read_text())
    preprocessing = Path(json.loads((run/'manifest.json').read_text())['preprocessing'])
    config_path = run/'eikonal_inversion.yaml'
    config = load_config(config_path if config_path.exists() else run/'config.yaml')
    splits = json.loads((run/'datasets.json').read_text())
    if (set(splits['training']) & set(splits['validation']) or set(splits['validation']) & set(splits['test'])
            or set(splits['training']) & set(splits['test'])):
        raise ValueError('Dataset overlap by event.')
    grid, a = grid_from_result(result)
    sample = input_sample(preprocessing, splits['validation'], grid, count)
    output.mkdir(parents=True, exist_ok=True)
    provenance = dict(run=str(run), trial=trial, selected_at=snapshot['snapshot'], model_file=str(result),
                      model_size_bytes=result.stat().st_size, model_mtime_ns=result.stat().st_mtime_ns,
                      stages=snapshot['trials'], new_forward_solves=False, test_evaluated=False)
    existing = output/'provenance.json'
    if existing.exists():
        old = json.loads(existing.read_text())
        if old['run'] != str(run) or old['trial'] != trial: raise ValueError('Diagnostic directory belongs to another pinned model.')
    write_json(existing, provenance); write_json(output/'best_summary_snapshot.json', summary)
    write_csv(output/'sample20_events.csv', sample['events']); write_csv(output/'sample20_station_inputs.csv', sample['stations'])
    write_csv(output/'sample20_observed_pairs.csv', sample['observed_pairs'])
    comparisons = loss_comparison(summary)
    saved_training = {}
    with h5py.File(result, 'r') as handle:
        saved_ids = set(handle['events'])
        if saved_ids != set(splits['training']): raise ValueError('Saved trial events do not match training membership.')
        for label in ('initial','final'):
            residuals = [group[label+'_residual_s'][()] for group in handle['events'].values()]
            statistics = residual_statistics(residuals, config['arrival_weighting'])
            statistics['saved_summary_arrival_s2'] = summary[label]['arrival']
            statistics['recomputed_minus_summary_s2'] = statistics['MSE_s2']-summary[label]['arrival']
            if not np.isclose(statistics['MSE_s2'],summary[label]['arrival'],rtol=1e-10,atol=1e-10):
                raise ValueError('Saved training residuals disagree with the reported objective.')
            saved_training[label] = statistics
    sample_feasibility = feasibility_report(sample['observed_pairs'],len(splits['validation']))
    write_json(output/'sample20_physical_feasibility.json',sample_feasibility)
    model = model_audit(grid, result, config, yaml.safe_load((preprocessing/'config.yaml').read_text()))
    previous_checks = {}
    for stage in ('synthetic_tests', 'gradient_verification'):
        path = run/stage/'report.json'
        if path.exists(): previous_checks[stage] = json.loads(path.read_text())
    station_checks = dict(stations_checked=len(sample['stations']),
                          all_explicit_UTC=all(utc(row['P_arrival_UTC']) is not None for row in sample['stations']),
                          all_reliable=all(row['reliable'] for row in sample['stations']),
                          max_station_pick_minus_channel_P_s=max((abs(row['station_pick_minus_earliest_channel_P_s']) for row in sample['stations'] if row['station_pick_minus_earliest_channel_P_s'] is not None), default=None),
                          max_coordinate_reconstruction_error_km=max(row['xyz_reconstruction_error_km'] for row in sample['events']+sample['stations']))
    report = dict(status='PRELIMINARY: saved results and metadata only; full forward diagnostics deferred',
                  run=str(run), trial=trial, loss_comparison=comparisons, model_audit=model,
                  implementation_checks=dict(P_field='station_p_arrival.time with reliable=True',
                      clock_reference='explicit UTC datetime differences, then t_s1-t_s2', origin_time_used=False,
                      window_relative_times_used=False, S_arrival_used=False, validation_training_overlap=False,
                      predicted_order='T_s1-T_s2', residual='observed_delta-predicted_delta',
                      normalization=config['arrival_weighting'], expected_formula='mean_events(mean_pairs(residual^2))' if config['arrival_weighting']=='events' else 'mean_all_pairs(residual^2)',
                      saved_training_events_match_split=True,
                      saved_training_residual_recomputation=saved_training,
                      sampled_station_checks=station_checks,
                      all_validation_hypocenters=sample['all_validation_hypocenter_checks'],
                      metadata_axis_label_discrepancy='Actual X east/Y north/Z up is correct; some output labels say the reverse. Original files unchanged.'),
                  existing_verification=previous_checks,
                  sample_physical_feasibility=sample_feasibility,
                  conclusions=dict(high_error_present_before_optimization=True,
                      generalization_gap_initial_s2=comparisons[1]['initial_MSE_s2']-comparisons[0]['initial_MSE_s2'],
                      generalization_gap_best_s2=comparisons[1]['best_trial_MSE_s2']-comparisons[0]['best_trial_MSE_s2'],
                      overfitting='Both training and validation improve; this alone does not establish or exclude overfitting. Validation selected the trial and is not an untouched test.',
                      pick_accuracy='Internal P/UTC consistency is not external validation of the automatic P picks.',
                      hypocenters='Coordinate/depth reconstruction can be checked; physical location accuracy needs independent uncertainties or relocations.',
                      velocity_model='Initial voxel values can match the intended model while the layered model is physically inaccurate or numerically smoothed.',
                      numerical_solver='Existing first-order homogeneous convergence is not a physical-grid accuracy bound. Fresh physical-grid homogeneous/refinement tests are pending.',
                      causal_attribution='No unique cause is established from saved scalar losses alone.'),
                  pending=['Validation MAE/median/max/tail fractions and outlier rankings',
                           '20-event theoretical station times and pair errors', 'Physical-grid homogeneous/source/interpolation/refinement tests'])
    write_json(output/'preliminary_report.json', report); write_csv(output/'loss_comparison.csv', comparisons)
    report_html(output, report, sample)
    return report, grid, a, config, splits, sample, preprocessing, summary


def full_analysis(run: Path, trial: int, output: Path, snapshot: dict, args) -> None:
    preprocessing = Path(json.loads((run/'manifest.json').read_text())['preprocessing'])
    with idle_guard(run, preprocessing):
        report, grid, a, config, splits, sample, preprocessing, summary = prepare(run, trial, output, snapshot, args.sample_events)
        from eikonal_inversion.storage import signature
        expected = signature([preprocessing/n for n in ('boundaries.hd5','voxel_info.hd5','config.yaml')],
                             dict(configuration=config, splits=splits))
        if expected != json.loads((run/'manifest.json').read_text())['input_signature']:
            raise ValueError('Input/configuration fingerprint changed since inversion.')
        from eikonal_inversion.objective import regularization, Objective
        events, audit = filtered_events(preprocessing, splits['validation'], grid, config)
        best_s = regularization(a, grid)[0]
        times = {}
        full_pairs, event_scores = [], []
        validation_stats = {}
        for name, field in [('initial', grid.reference), ('best_trial', best_s)]:
            times[name] = travel_times(grid, field, events, config['solver']['refinement'], args.device)
            rows, event_rows, residuals = pair_tables(events, times[name], name, config['arrival_weighting'])
            full_pairs.extend(rows); event_scores.extend(event_rows)
            validation_stats[name] = residual_statistics(residuals, config['arrival_weighting'])
            objective_config = deepcopy(config); objective_config['device']=args.device; objective_config['solver']['workers']=1
            objective = Objective(grid, events, objective_config, mode=summary['metadata']['source_mode'])
            try: independent = objective.evaluate(np.zeros(grid.shape) if name=='initial' else a, gradient=False).metrics['arrival']
            finally: objective.close()
            validation_stats[name]['existing_objective_recomputation_s2'] = independent
            validation_stats[name]['manual_objective_absolute_difference_s2'] = abs(independent-validation_stats[name]['MSE_s2'])
            if not np.isclose(independent, validation_stats[name]['MSE_s2'], rtol=1e-9, atol=1e-9):
                raise RuntimeError('Manual residual MSE disagrees with the existing objective.')
        selected_ids = {row['event_id'] for row in sample['events']}
        selected = [event for event in events if event.id in selected_ids]
        station_rows = []
        for index, event in enumerate(events):
            if event.id not in selected_ids: continue
            for k, sid in enumerate(event.stations):
                metadata = next(row for row in sample['stations'] if row['event_id']==event.id and row['station']==sid)
                station_rows.append(dict(metadata, T_initial_s=float(times['initial'][index][k]), T_best_trial_s=float(times['best_trial'][index][k])))
        sample_pairs = [row for row in full_pairs if row['event_id'] in selected_ids]
        write_csv(output/'sample20_station_times.csv', station_rows); write_csv(output/'sample20_pair_errors.csv', sample_pairs)
        write_csv(output/'validation_all_pairs.csv', full_pairs)
        write_csv(output/'validation_event_contributions.csv', sorted(event_scores, key=lambda row:row['contribution_to_objective_s2'], reverse=True))
        write_csv(output/'validation_worst_pairs.csv', sorted(full_pairs, key=lambda row:row['contribution_to_objective_s2'], reverse=True)[:100])
        station_scores = {}
        for row in full_pairs:
            for sid in (row['station1'], row['station2']):
                key=(row['model'],sid)
                station_scores[key]=station_scores.get(key,0.)+.5*row['contribution_to_objective_s2']
        write_csv(output/'validation_station_contributions.csv', [dict(model=k[0],station=k[1],half_pair_contribution_s2=v) for k,v in sorted(station_scores.items(),key=lambda item:item[1],reverse=True)])
        report['homogeneous_checks'] = homogeneous_checks(grid, selected, args.homogeneous_velocity, args.refinements, args.device, output)
        refinement_rows = []
        refinement_predictions = {}
        for level in args.refinements:
            for name, field in [('initial',grid.reference),('best_trial',best_s)]:
                values = travel_times(grid,field,selected,level,args.device)
                refinement_predictions[(name,level)] = [station_times[event.pair_i]-station_times[event.pair_j]
                                                       for event,station_times in zip(selected,values)]
                _,_,errors=pair_tables(selected,values,name,config['arrival_weighting'])
                refinement_rows.append(dict(model=name,refinement=level,**residual_statistics(errors,config['arrival_weighting'])))
        write_json(output/'reference_model_refinement.json', refinement_rows)
        finest=max(args.refinements)
        report['refinement_sensitivity']={}
        for name in ('initial','best_trial'):
            report['refinement_sensitivity'][name]={str(level):residual_statistics(
                [coarse-fine for coarse,fine in zip(refinement_predictions[(name,level)],refinement_predictions[(name,finest)])],config['arrival_weighting'])
                for level in args.refinements}
        with h5py.File(output/'validation_diagnostics.hd5','w') as handle:
            for index,event in enumerate(events):
                group=handle.create_group(event.id);group.create_dataset('observed_delta_t_s',data=event.observed)
                for name in times:
                    group.create_dataset(name+'_station_T_s',data=times[name][index])
                    group.create_dataset(name+'_residual_s',data=event.observed-(times[name][index][event.pair_i]-times[name][index][event.pair_j]))
        report['status']='FULL forward diagnostics completed; no optimization performed'
        report['validation_statistics']=validation_stats; report['pending']=[]
        report['validation_input_audit']=audit
        report['top_event_contributions']=sorted(event_scores,key=lambda row:row['contribution_to_objective_s2'],reverse=True)[:20]
        report['conclusions']['numerical_solver']='Use measured homogeneous and fixed-model refinement differences; these do not by themselves prove data-pick or hypocenter errors.'
        report['conclusions']['outlier_attribution']='Large residuals or station contributions identify cases to inspect, not the physical cause.'
        write_json(output/'full_report.json',report)
        report_html(output,report,sample,station_rows,sample_pairs)
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig,axis=plt.subplots(figsize=(8,4))
        for name in ('initial','best_trial'):
            values=np.array([row['residual_s'] for row in full_pairs if row['model']==name]);axis.hist(values,bins=80,alpha=.5,label=name)
        axis.set(xlabel='Validation pair residual (s)',ylabel='Number of pairs');axis.legend();fig.tight_layout();fig.savefig(output/'validation_residuals.png',dpi=150);plt.close(fig)


def main(argv=None) -> int:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir',type=Path,required=True)
    parser.add_argument('--trial',type=int,help='Pin a completed trial; default is best at script start')
    parser.add_argument('--output',type=Path)
    parser.add_argument('--full',action='store_true',help='Fresh forward solves, refused while an inversion is active')
    parser.add_argument('--device',choices=['cpu','gpu'],default='cpu')
    parser.add_argument('--sample-events',type=int,default=20)
    parser.add_argument('--homogeneous-velocity',type=float,default=5.)
    parser.add_argument('--refinements',type=int,nargs='+',default=[1,2,4])
    args=parser.parse_args(argv)
    if args.sample_events<1 or args.homogeneous_velocity<=0 or min(args.refinements)<1:parser.error('Invalid diagnostic settings.')
    try:
        os.nice(10)  # lower priority for this process only, never the active Optuna
    except (AttributeError,OSError):pass
    run=args.run_dir.resolve();trial,snapshot=choose_trial(run,args.trial)
    output=(args.output or Path(__file__).resolve().parent/('arrival_audit_'+run.name+f'_trial_{trial:04d}')).resolve()
    if args.full:full_analysis(run,trial,output,snapshot,args)
    else:prepare(run,trial,output,snapshot,args.sample_events)
    print('Diagnostic outputs:',output)
    print('No optimizer, FNN, test-set evaluation or modifications to the inversion run were performed.')
    return 0


if __name__=='__main__':
    try:raise SystemExit(main())
    except (RuntimeError,ValueError) as error:print(str(error),file=sys.stderr);raise SystemExit(2)
