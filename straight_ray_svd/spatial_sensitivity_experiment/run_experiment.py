"""Benchmark and independently execute selected spatial-kernel cases."""
import argparse
import csv
from itertools import product
from pathlib import Path
import resource
import tempfile
import time

import h5py
import numpy as np
import yaml

from ..heterogeneous_wave_experiment.wave import compile_solver
from .compute_kernels import Forward, OBSERVATIONS, Picking, compute, geometry
from .kernel_metrics import comparators, distances, metric, select_voxels
from .kernel_validation import controls, validate
from .source_sensitivity import compare, moved_sources


def write_csv(path, rows):
    if rows:
        with path.open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def case(propagate, config, output, model, freq, source, tag, *, benchmark=False, fixed=None, repair=False):
    started = time.perf_counter()
    folder = output/tag
    folder.mkdir(parents=True, exist_ok=True)
    path = folder/'kernels.h5'
    if path.exists() and not repair:
        raise FileExistsError(path)
    grid = geometry(config)
    station = np.asarray(config['station_km'])
    forward = Forward(propagate, config, model, freq, source, grid)
    previous = None
    if repair:
        with h5py.File(path) as old:
            if old.attrs.get('exterior_padding', '')=='fixed':
                return path, None
            previous = {key: old[key][:] for key in ('baseline_trace', 'selected', 'kernels_km', 'picks_plus_s',
                                                    'picks_minus_s', 'plus_peak_switch', 'minus_peak_switch')}
        with (folder/'runtime.csv').open() as stream:
            previous_runtime = next(csv.DictReader(stream))
    baseline = forward.simulate() if previous is None else previous['baseline_trace']
    picker = Picking(baseline, forward.dt, freq, config['window_cycles'])
    forward.required_samples = int(np.flatnonzero(picker.analytic_taper)[-1])+1
    rays = comparators(grid, forward, source, station)
    distance = distances(grid, source, station)
    selected = (select_voxels(distance, config, np.flatnonzero(rays['eikonal']>0))
                if fixed is None else fixed)
    if benchmark:
        estimate = (2*len(selected)+1)*forward.seconds
        print(f'{tag}: first shot {forward.seconds:.3f}s; estimated sweep {estimate:.1f}s', flush=True)
    rerun_voxels = 0
    if previous is None:
        data = compute(forward, picker, selected)
        sweep_count, sweep_time = forward.count, forward.seconds
    else:
        selected = previous['selected']
        cells = np.asarray(np.unravel_index(selected,grid.shape)).T[:, :2]
        edge = selected[np.any((cells==0)|(cells==np.asarray(grid.shape[:2])-1),axis=1)]
        updated = compute(forward,picker,edge)
        data = {key: previous[key] for key in updated}
        for key in updated:
            data[key][...,edge] = updated[key][...,edge]
        rerun_voxels = len(edge)
        sweep_count = int(previous_runtime['sweep_solves'])
        sweep_time = float(previous_runtime['wave_sweep_s'])

    metrics = []
    for w, duration in enumerate(config['window_cycles']):
        for name, kernel in (dict(zip(OBSERVATIONS, data['kernels_km'][w])) |
                             {key: rays[key] for key in ('straight', 'eikonal')}).items():
            support = np.full(len(distance), np.nan)
            support[selected] = kernel[selected]
            flags = (data['plus_peak_switch'][w] | data['minus_peak_switch'][w])
            n = int(flags[OBSERVATIONS.index(name)-1].sum()) if name in ('amplitude', 'envelope') else 0
            metrics.append(dict(case=tag, model=model, frequency_hz=freq, window_cycles=duration,
                                method=name, partial=len(selected)!=len(distance), switched_voxels=n,
                                **metric(support, rays['straight'], distance, config['corridor_m'])))
    validation, deltas = validate(forward, picker, data['kernels_km'], selected, rays, config)
    write_csv(folder/'multi_voxel.csv', validation)
    summary = []
    for method in OBSERVATIONS:
        subset = [row for row in validation if row['observable']==method]
        actual = np.asarray([row['actual_s'] for row in subset])
        summary.append(dict(case=tag, observable=method, trials=len(actual),
                            actual_rms_s=np.sqrt(np.mean(actual**2)),
                            **{key.replace('_s','_rmse_s'):
                               np.sqrt(np.mean((np.asarray([row[key] for row in subset])-actual)**2))
                               for key in ('wave_kernel_s','straight_s','eikonal_s')}))
    write_csv(folder/'validation_summary.csv',summary)

    write_csv(folder/'metrics.csv', metrics)
    control = None
    if benchmark:
        control = controls(propagate, config, forward, picker, data['kernels_km'], selected, distance, rays['straight'])
        write_csv(folder/'numerical_checks.csv', control)
    with h5py.File(folder/'kernels.incomplete.h5', 'w') as archive:
        fields = data | rays | dict(selected=selected, minimum_distance_km=distance, source_km=source,
                                    station_km=station, nodal_slowness_s_per_km=forward.slowness,
                                    reference_s_per_km=forward.voxel_reference, wave_voxel_ids=forward.voxel_ids,
                                    windows_cycles=config['window_cycles'], baseline_picks_s=picker.baseline,
                                    baseline_trace=baseline, analytic_taper=picker.analytic_taper, validation_delta_s_per_km=deltas,
                                    observations=np.asarray(OBSERVATIONS,dtype=h5py.string_dtype()))
        for key, value in fields.items():
            archive[key] = value
        archive.attrs.update(model=model, frequency_hz=freq, voxel_km=grid.spacing[0], wave_dx_km=forward.dx,
                             wave_dt_s=forward.dt, padding_km=forward.padding, threshold=picker.threshold,
                             window_start_sample=picker.start, window_stop_samples=picker.stops,
                             completed_voxels=len(selected), total_voxels=len(distance), perturbation_fraction=.01,
                             exterior_padding='fixed')
    (folder/'kernels.incomplete.h5').replace(path)
    elapsed = time.perf_counter()-started
    count = forward.count + (int(previous_runtime['total_wave_solves']) if previous is not None else 0)
    wave_seconds = forward.seconds + (float(previous_runtime['wave_seconds']) if previous is not None else 0.)
    elapsed += float(previous_runtime['elapsed_s']) if previous is not None else 0.
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024
    if previous is not None:
        peak = max(peak,float(previous_runtime['peak_rss_mib']))
    write_csv(folder/'runtime.csv', [dict(case=tag, sweep_solves=sweep_count, total_wave_solves=count,
                                         wave_sweep_s=sweep_time, wave_seconds=wave_seconds,
                                         mean_wave_s=wave_seconds/count, elapsed_s=elapsed, peak_rss_mib=peak,
                                         hardware='CPU single-threaded C++ finite differences',
                                         repeated_boundary_edge_voxels=rerun_voxels)])
    print(f'{tag}: {forward.count} solves in {elapsed:.1f}s',flush=True)
    from .visualization import plot_case
    plot_case(folder, path, config)
    return path, control


def expansion(config, output, propagate, group):
    source = np.asarray(config['source_km'])
    initial = output/'homogeneous_5'/'kernels.h5'
    if not initial.exists():
        raise ValueError('Run the homogeneous 5 Hz benchmark first')
    with h5py.File(initial) as f:
        baseline_selected = f['selected'][:]
    if group in ('media','frequency'):
        candidates = ((model,5) for model in config['models'] if model!='homogeneous') if group=='media' else (
            (model,frequency) for model,frequency in product(('homogeneous',),config['frequencies_hz']) if frequency!=5)
        for model, frequency in candidates:
            tag = f'{model}_{frequency}'
            if not (output/tag/'kernels.h5').is_file():
                case(propagate, config, output, model,frequency,source,tag)
    elif group == 'shift':
        for radius, direction, moved in moved_sources(source,config):
            tag = f'homogeneous_5_shift_{radius}m_{direction[0]}_{direction[1]}'
            if not (output/tag/'kernels.h5').is_file():
                case(propagate, config, output, 'homogeneous',5,moved,tag,fixed=baseline_selected)
        summarize_shifts(config, output)


def summarize_shifts(config, output):
    initial = output/'homogeneous_5'/'kernels.h5'
    nominal = config['window_cycles'].index(config['nominal_window_cycles'])
    source = np.asarray(config['source_km'])
    with h5py.File(initial) as f:
        baseline = {key:f[key][:] for key in ('kernels_km','straight','eikonal','minimum_distance_km')}
    rows = []
    for radius, direction, _ in moved_sources(source, config):
        path = output/f'homogeneous_5_shift_{radius}m_{direction[0]}_{direction[1]}'/'kernels.h5'
        if not path.is_file():
            continue
        with h5py.File(path) as f:
            common = f['selected'][:]
            fields = dict(zip(OBSERVATIONS,f['kernels_km'][nominal]))
            fields.update({key:f[key][:] for key in ('straight','eikonal')})
            for name, kernel in fields.items():
                a = baseline['kernels_km'][nominal,OBSERVATIONS.index(name)] if name in OBSERVATIONS else baseline[name]
                b = kernel.copy()
                mask = ~np.isin(np.arange(len(a)),common)
                a = a.copy()
                a[mask] = b[mask] = np.nan
                rows.append(dict(radius_m=radius,direction_x=direction[0],direction_y=direction[1],method=name,
                                 **compare(a,b,geometry(config),baseline['minimum_distance_km'],f['minimum_distance_km'][:])))
    write_csv(output/'source_sensitivity.csv',rows)


def full_scan(propagate, config, output):
    """Explicit, independent scan on every inversion voxel."""
    source = np.asarray(config['source_km'])
    config = config | {'pilot_voxels': int(np.prod(geometry(config).shape))}
    for model, frequency in product(config['models'],config['frequencies_hz']):
        tag = f'{model}_{frequency}'
        case(propagate, config, output, model,frequency,source,tag)
        for radius, direction, moved in moved_sources(source,config):
            case(propagate, config, output, model,frequency,moved,
                 f'{tag}_shift_{radius}m_{direction[0]}_{direction[1]}')


def summarize(output, config):
    """Combine the completed pilot cases and report ray support on their masks."""
    tables = {name: [] for name in ('metrics.csv', 'validation_summary.csv', 'runtime.csv')}
    ray_support = []
    summary = []
    maximum, files = 0., []
    nominal = config['window_cycles'].index(config['nominal_window_cycles'])
    for case_path in sorted(output.iterdir()):
        if case_path.name == 'boundary_screen' or not (case_path/'kernels.h5').is_file():
            continue
        for filename, rows in tables.items():
            with (case_path/filename).open() as stream:
                rows.extend(csv.DictReader(stream))
        files.append(case_path)
        with h5py.File(case_path/'kernels.h5') as archive:
            maximum = max(maximum, np.nanmax(abs(archive['kernels_km'][nominal])),
                          archive['straight'][:].max(),archive['eikonal'][:].max())
            selected = archive['selected'][:]
            for name in ('straight', 'eikonal'):
                ray = archive[name][:]
                total = ray.sum()
                ray_support.append(dict(case=case_path.name, method=name,
                                        length_km=total, sampled_length_km=ray[selected].sum(),
                                        sampled_fraction=ray[selected].sum()/total))
    for filename, rows in tables.items():
        write_csv(output/f'pilot_{filename}',rows)
    write_csv(output/'ray_support.csv',ray_support)
    from .visualization import plot_case
    for folder in files:
        plot_case(folder,folder/'kernels.h5',config,shared_limit=maximum)
    for row in tables['runtime.csv']:
        if '_shift_' not in row['case']:
            summary.append(float(row['wave_sweep_s'])/int(row['sweep_solves']))
    if summary:
        write_csv(output/'pilot_budget.csv', [dict(cases=len(tables['runtime.csv']),
             pilot_solves=sum(int(r['total_wave_solves']) for r in tables['runtime.csv']),
             summed_case_wall_s=sum(float(r['elapsed_s']) for r in tables['runtime.csv']),
             peak_rss_mib_per_case=max(float(r['peak_rss_mib']) for r in tables['runtime.csv']),
             full_sweep_solves=31212, median_pilot_base_s_per_shot=np.median(summary),
             median_shot_cost_projection_full_s=np.median(summary)*31212)])



def main():
    directory = Path(__file__).parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['benchmark','media','frequency','shift','full','summarize','fix-padding'])
    parser.add_argument('--config', type=Path, default=directory/'config.yaml')
    parser.add_argument('--output', type=Path, default=directory/'results')
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())
    if args.stage=='summarize':
        summarize_shifts(config,args.output)
        summarize(args.output,config)
        return
    if args.stage=='full':
        if not (args.output/'homogeneous_5/numerical_checks.csv').exists():
            parser.error('Complete the homogeneous pilot and inspect its numerical checks before the full scan.')
        args.output = args.output/'full'
    with tempfile.TemporaryDirectory() as binary:
        propagate = compile_solver(binary)
        if args.stage=='benchmark':
            case(propagate, config, args.output, 'homogeneous',5,np.asarray(config['source_km']),
                 'homogeneous_5',benchmark=True)
        elif args.stage=='fix-padding':
            for folder in sorted(args.output.iterdir()):
                path = folder/'kernels.h5'
                if folder.name=='boundary_screen' or not path.is_file() or not (folder/'runtime.csv').is_file():
                    continue
                with h5py.File(path) as archive:
                    model, frequency = archive.attrs['model'], archive.attrs['frequency_hz']
                    source = archive['source_km'][:]
                case(propagate,config,args.output,model,frequency,source,folder.name,repair=True)
        elif args.stage=='full':
            full_scan(propagate, config,args.output)
        else:
            expansion(config, args.output, propagate,args.stage)


if __name__ == '__main__':
    main()
