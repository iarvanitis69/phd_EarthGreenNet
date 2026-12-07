"""Benchmark and run a stratified or full acoustic sensitivity experiment."""
import argparse
import csv
from itertools import combinations, product
from pathlib import Path
import resource
import tempfile
import time

import h5py
import numpy as np
from scipy.ndimage import map_coordinates
import yaml

from earthgreen.eikonal_data import Geometry
from ..build_sparse_matrix import Event, assemble
from ..svd_inversion import Inversion
from .wave import (Acoustic, DIAGNOSTICS, DX_KM, DT, SIZE, SOURCES, STATIONS, V0,
                   compile_solver, diagnose, random_slowness)


METHODS = {'P': 0, 'amplitude_peak': 1, 'envelope_peak': 2, 'energy_centroid': 3}
PAIRS = np.asarray(list(combinations(range(len(STATIONS)), 2)))


def write_csv(path, rows):
    if rows:
        with path.open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def positions(seed, radii):
    angles = np.random.default_rng(np.random.SeedSequence([seed, 171])).uniform(0, 2*np.pi, len(SOURCES))
    direction = np.c_[np.cos(angles), np.sin(angles)]
    return SOURCES[:, None, :] + direction[:, None, :]*np.r_[0, radii][None, :, None]/1000


def sensitivity(picks, radii, labels):
    delta = picks[:, 1:, :, :4]-picks[:, :1, :, :4]
    differential = delta[:, :, PAIRS[:, 0]]-delta[:, :, PAIRS[:, 1]]
    rows = []
    for i, radius in enumerate(radii):
        for kind, values in [('absolute', delta[:, i]), ('station_pair', differential[:, i])]:
            rms = np.sqrt(np.mean(values**2, axis=(0, 1)))
            ratios = {f'q_{key}': rms[j]/rms[0] if rms[0] > 0 else np.nan
                      for key, j in METHODS.items() if j}
            rows.append(dict(**labels, displacement_m=radius, timing=kind, samples=len(values)*values.shape[1],
                             **{f'rms_{key}_s': rms[j] for key, j in METHODS.items()}, **ratios))
    return rows


def aggregate(rows):
    result = []
    groups = {}
    for row in rows:
        key = tuple(row[name] for name in ('percent', 'correlation_m', 'frequency_hz', 'displacement_m', 'timing'))
        groups.setdefault(key, []).append(row)
    for (percent, length, hz, radius, timing), values in groups.items():
        counts = [v['samples'] for v in values]
        rms = {name: np.sqrt(np.average([v[f'rms_{name}_s']**2 for v in values], weights=counts))
               for name in METHODS}
        summary = dict(percent=percent, correlation_m=length, frequency_hz=hz,
                       displacement_m=radius, timing=timing, seeds=len(values))
        summary.update({f'rms_{name}_s': r for name, r in rms.items()})
        for name in list(METHODS)[1:]:
            q = np.asarray([v[f'q_{name}'] for v in values])
            finite = q[np.isfinite(q)]
            summary.update({f'q_{name}_pooled': rms[name]/rms['P'] if rms['P'] else np.nan,
                            f'q_{name}_seed_mean': finite.mean() if len(finite) else np.nan,
                            f'q_{name}_seed_std': finite.std(ddof=1) if len(finite)>1 else np.nan,
                            f'q_{name}_seed_p05': np.percentile(finite, 5) if len(finite) else np.nan,
                            f'q_{name}_seed_p95': np.percentile(finite, 95) if len(finite) else np.nan,
                            f'q_{name}_seeds_below_one': int((finite<1).sum())})
        result.append(summary)
    return result


def invert(group, rows, summary, radii):
    """Use one SVD/filter for P, peaks and centroid on each selected seed."""
    choices = {r['displacement_m'] for r in summary if r['timing']=='station_pair'
               and r['q_envelope_peak_pooled'] < 1}
    grid = Geometry((8, 8, 1), np.zeros(3), np.array([.8, .8, 1.]), {}, {})
    receiver_xyz = np.c_[STATIONS, np.full(len(STATIONS), .5)]
    reference = np.full(64, 1/V0)
    reports = []
    for name in group:
        if not name.startswith('seed_'):
            continue
        seed_group = group[name]
        seed = int(name.split('_')[1])
        q_by_radius = {r['displacement_m']: r['q_envelope_peak'] for r in rows
                       if r['seed']==seed and r['timing']=='station_pair'}
        picks = seed_group['diagnostics'][:]
        source = seed_group['source_km'][:]
        truth = seed_group['coarse_truth_s_per_km'][:]
        for j, radius in enumerate(radii, 1):
            seed_qualifies = q_by_radius[radius] < 1
            if radius not in choices and not seed_qualifies:
                continue
            events = [Event(f'{i}/{k}', np.r_[source[i,k], .5], list(range(len(STATIONS))),
                            receiver_xyz, picks[i,k,:,:4]) for i in range(len(source)) for k in (0,j)]
            _, matrix, b = assemble(events, grid)
            solver = Inversion(matrix, reference, 64)
            damping = .1*solver.s[0]
            fit = solver.estimate(b, 0., damping, 0.)
            model = fit['model']
            out = seed_group.require_group('svd').create_group(f'{radius}_m')
            out['estimated_s_per_km'] = model
            out['resolution_diagonal'] = fit['resolution_diagonal']
            out['singular_values_km'] = solver.s
            out.attrs.update(lambda_km=damping, seed_q=q_by_radius[radius], pooled_trigger=radius in choices)
            active = solver.active
            for key, k in METHODS.items():
                misfit = (model[:,k]-truth)**2
                reports.append(dict(percent=group.attrs['percent'], correlation_m=group.attrs['correlation_m'],
                                    frequency_hz=group.attrs['frequency_hz'], seed=seed, displacement_m=radius,
                                    method=key, seed_q=q_by_radius[radius], seed_trigger=seed_qualifies,
                                    pooled_trigger=radius in choices, rank=fit['effective_rank'],
                                    equations=matrix.shape[0], unknowns=matrix.shape[1], lambda_km=damping,
                                    model_rmse_s_per_km=np.sqrt(misfit.mean()),
                                    active_rmse_s_per_km=np.sqrt(misfit[active].mean()),
                                    reference_rmse_s_per_km=np.sqrt(np.mean((reference-truth)**2)),
                                    active_reference_rmse_s_per_km=np.sqrt(np.mean((reference[active]-truth[active])**2))))
    return reports


def simulation_model(propagate, medium, frequency, correlation_m):
    # Low-frequency waves and smooth fields admit a verified coarser spatial mesh.
    if frequency == 2 and (correlation_m == 0 or correlation_m >= 250):
        dx = .05
        axis = np.arange(round(DX_KM*(len(medium)-1)/dx)+1)*dx/DX_KM
        index = np.asarray(np.meshgrid(axis, axis, indexing='ij'))
        sampled = map_coordinates(medium, index, order=1)
        return Acoustic(propagate, sampled, frequency, dx=dx, padding_nodes=round(2.8/dx))
    return Acoustic(propagate, medium, frequency, padding_nodes=140 if frequency==2 else 0)


def low_frequency_mesh_check(propagate):
    """Match the 50 m wave grid against the 20 m grid at identical boundaries."""
    rows = []
    radii = [50, 500]
    source_positions = positions(42, radii)
    for percent, length in [(0, 0), (20, 500)]:
        medium = random_slowness(percent, length, 42)
        for model in (simulation_model(propagate, medium, 2, length),
                      Acoustic(propagate, medium, 2, padding_nodes=140)):
            traces = np.asarray([[model.simulate(source)[0] for source in group] for group in source_positions])
            scale = abs(traces[:, 0]).max()
            picks = np.asarray([[diagnose(trace, model.dt, 2, scale) for trace in group] for group in traces])
            rows.extend(sensitivity(picks, radii, dict(percent=percent, correlation_m=length, frequency_hz=2,
                                                      seed=42, dx_m=1000*model.dx)))
    return rows


def numerical_checks(propagate):
    """Check time/space refinement and residual outer-boundary contamination."""
    rows = []
    grid = np.indices((2*SIZE-1,)*2)/2
    hardest = random_slowness(20, 100, 42)
    for level, medium in [(0, random_slowness(0, 0, 42)), (20, hardest)]:
        base = Acoustic(propagate, medium, 10)
        refined = Acoustic(propagate, map_coordinates(medium, grid, order=1), 10,
                           dx=DX_KM/2, dt=DT/2)
        extension = 40
        offset = extension*DX_KM
        extended = Acoustic(propagate, np.pad(medium, extension, mode='edge'), 10,
                            stations=STATIONS+offset)
        samples = []
        for source in (SOURCES[0], SOURCES[0]+np.array([.05, 0])):
            coarse = base.simulate(source)[0]
            fine = refined.simulate(source)[0]
            space = extended.simulate(source+offset)[0]
            scale = abs(coarse).max()
            samples.append([diagnose(coarse, base.dt, 10, scale),
                            diagnose(fine, refined.dt, 10, scale),
                            diagnose(space, extended.dt, 10, scale)])
        before, after = np.asarray(samples)
        for k, label in [(1, 'space_time_refinement'), (2, 'extended_boundary')]:
            for method, j in METHODS.items():
                rms = np.sqrt(np.mean((before[0,:,j]-before[k,:,j])**2))
                shift = after[:,:,j]-before[:,:,j]
                error = np.sqrt(np.mean((shift[0]-shift[k])**2))
                rows.append(dict(percent=level, check=label, method=method, nominal_rms_s=rms,
                                 displacement_response_rms_error_s=error))
    return rows


def boundary_response_checks(propagate):
    """Compare displacement responses with the sponge moved farther out."""
    rows = []
    radii = [50, 500]
    sources = positions(42, radii)
    for hz, normal_padding, extra_padding in [(2, 140, 180), (5, 0, 40)]:
        for percent in (0, 20):
            length = 500 if percent else 0
            slowness = random_slowness(percent, length, 42)
            for padding in (normal_padding, extra_padding):
                model = Acoustic(propagate, slowness, hz, padding_nodes=padding)
                traces = np.asarray([[model.simulate(source)[0] for source in group] for group in sources])
                scale = abs(traces[:, 0]).max()
                picks = np.asarray([[diagnose(trace, model.dt, hz, scale) for trace in group] for group in traces])
                rows.extend(sensitivity(picks, radii, dict(percent=percent, correlation_m=length,
                                                          frequency_hz=hz, seed=42, padding_km=model.offset)))
    return rows


def run(config, output, mode):
    if len(set(config['seeds'])) < 10:
        raise ValueError('at least 10 distinct seeds are required')
    all_configs = [(0, 0, hz) for hz in config['frequencies_hz']]
    all_configs += list(product([p for p in config['levels_percent'] if p],
                                config['correlation_lengths_m'], config['frequencies_hz']))
    selected = config['pilot'] if mode=='pilot' else all_configs
    radii = config['displacements_m']
    rows, summaries, inversions, costs = [], [], [], []
    actual_shots = len(SOURCES)*(len(radii)+1)
    start = time.perf_counter()
    temp_h5 = output/'results.incomplete.h5'
    with tempfile.TemporaryDirectory() as binary:
        propagate = compile_solver(binary)
        shot_costs = {}
        def benchmark_key(length, hz):
            return hz, 500 if hz == 2 and (length == 0 or length >= 250) else 100

        for hz, length in sorted({benchmark_key(length, hz) for _, length, hz in all_configs}):
            benchmark = simulation_model(propagate, random_slowness(20, length, 42), hz, length)
            tick = time.process_time()
            for source in SOURCES:
                benchmark.simulate(source)
            shot_costs[hz, length] = (time.process_time()-tick)/len(SOURCES)
        cost = float(np.mean(list(shot_costs.values())))
        full_shots = len(all_configs)*actual_shots*len(config['seeds'])
        full_estimate = actual_shots*len(config['seeds'])*sum(
            shot_costs[benchmark_key(length, hz)] for _, length, hz in all_configs)
        pilot_estimate = actual_shots*len(config['seeds'])*sum(
            shot_costs[benchmark_key(length, hz)] for _, length, hz in selected)
        print(f'Benchmark {cost:.3f} s/shot; pilot {len(selected)*actual_shots*len(config["seeds"])} shots, '
              f'estimated propagation {pilot_estimate:.0f} s; full {full_shots} shots, {full_estimate:.0f} s',
              flush=True)
        checks = numerical_checks(propagate)
        write_csv(output/'numerical_checks.csv', checks)
        write_csv(output/'boundary_response_checks.csv', boundary_response_checks(propagate))
        write_csv(output/'low_frequency_mesh_check.csv', low_frequency_mesh_check(propagate))
        with h5py.File(temp_h5, 'w') as archive:
            archive.attrs.update(config_yaml=yaml.safe_dump(config), mode=mode,
                                 benchmark_s_per_shot=cost, full_shots=full_shots,
                                 full_estimated_propagation_s=full_estimate, dx_km=DX_KM, dt_s=DT,
                                 normalization='max absolute baseline pressure across all shots and receivers within seed/config')
            archive['stations_km'] = STATIONS
            archive['receiver_pairs'] = PAIRS
            archive['displacements_m'] = [0, *radii]
            archive['diagnostic_names'] = np.asarray(DIAGNOSTICS, dtype=h5py.string_dtype())
            for percent, length, frequency in selected:
                tick = time.perf_counter()
                group = archive.create_group(f'p{percent}_l{length}_f{frequency}')
                group.attrs.update(percent=percent, correlation_m=length, frequency_hz=frequency)
                subset = []
                for index, seed in enumerate(config['seeds']):
                    medium = random_slowness(percent, length, seed)
                    model = simulation_model(propagate, medium, frequency, length)
                    source_positions = positions(seed, radii)
                    traces = []
                    target = group.create_group(f'seed_{seed}')
                    for i, source_group in enumerate(source_positions):
                        shot_group = []
                        for j, source in enumerate(source_group):
                            snapshots = index==0 and i==0 and j in (0,len(radii))
                            trace, fields, times = model.simulate(source, snapshots)
                            shot_group.append(trace)
                            if snapshots:
                                snap = target.create_group(f'snapshots_{[0,*radii][j]}m')
                                snap['pressure'] = fields
                                snap['time_s'] = times
                                snap['source_km'] = source
                                snap.attrs['dx_km'] = model.dx
                        traces.append(shot_group)
                    traces = np.asarray(traces)
                    scale = abs(traces[:,0]).max()
                    diagnostics = np.asarray([[diagnose(trace, model.dt, frequency, scale) for trace in shots]
                                              for shots in traces])
                    target.create_dataset('seismograms_pressure', data=traces, compression='gzip', shuffle=True)
                    target['time_s'] = model.time
                    target['source_km'] = source_positions
                    target['diagnostics'] = diagnostics
                    target.create_dataset('slowness_s_per_km', data=medium, compression='gzip', shuffle=True)
                    target['coarse_truth_s_per_km'] = medium[:-1,:-1].reshape(8,40,8,40).mean(axis=(1,3)).ravel()
                    target.attrs.update(normalization=float(scale), cfl=model.cfl,
                                        padding_km=model.offset, wave_dx_km=model.dx, wave_dt_s=model.dt,
                                        points_per_wavelength_at_twice_f0=model.points_per_wavelength,
                                        realized_std_percent=float(medium.std()*V0*100))
                    archive.flush()
                    subset.extend(sensitivity(diagnostics, radii, dict(percent=percent, correlation_m=length,
                                                                     frequency_hz=frequency, seed=seed)))
                summary = aggregate(subset)
                rows.extend(subset)
                summaries.extend(summary)
                inversions.extend(invert(group, subset, summary, radii))
                elapsed = time.perf_counter()-tick
                costs.append(dict(percent=percent, correlation_m=length, frequency_hz=frequency,
                                  wave_solves=actual_shots*len(config['seeds']), elapsed_s=elapsed))
                print(f'{group.name}: {elapsed:.1f} s', flush=True)
                write_csv(output/'sensitivity_by_seed.csv', rows)
                write_csv(output/'sensitivity_summary.csv', summaries)
                write_csv(output/'conditional_svd.csv', inversions)
                write_csv(output/'configuration_runtime.csv', costs)
            runtime = dict(elapsed_s=time.perf_counter()-start,
                           peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
                           configurations=len(selected), wave_solves=sum(c['wave_solves'] for c in costs),
                           full_configurations=len(all_configs), full_shots=full_shots,
                           full_estimated_propagation_s=full_estimate)
            archive.attrs.update(runtime)
    temp_h5.replace(output/'results.h5')
    write_csv(output/'runtime.csv', [runtime])
    from .plots import plot_results
    plot_results(output, summaries)


def main():
    directory = Path(__file__).parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['pilot', 'full'], default='pilot', nargs='?')
    parser.add_argument('--config', type=Path, default=directory/'config.yaml')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    output = args.output or directory.parent/'results/heterogeneous_wave_experiment'/args.mode
    if (output/'results.h5').exists():
        parser.error('Output already contains a completed experiment. Choose a new --output.')
    output.mkdir(parents=True, exist_ok=True)
    run(yaml.safe_load(args.config.read_text()), output, args.mode)


if __name__ == '__main__':
    main()
