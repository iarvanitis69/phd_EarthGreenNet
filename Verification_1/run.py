"""Run or resume all homogeneous-velocity noise experiments with live progress."""
from __future__ import annotations

if __package__ in (None, ''):
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
from datetime import datetime
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing
import hashlib
import json
import logging
from pathlib import Path
import shutil
import sys
import time

import h5py
import numpy as np
import optuna
import yaml

from Verification_1.geometry import load_grid, sha256
from Verification_1.data import generate, save_inputs, load_inputs, make_problem
from Verification_1.optimization import profile_search
from Verification_1.reporting import evaluate_level, comparison_report

ROOT = Path(__file__).resolve().parent


def run_noise_level(config: dict, folder: Path, level: int, grid, data) -> dict:
    """One independent full experiment; no cross-noise warm starts or solutions."""
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    subfolder = folder / f'noise_{level:03d}_ms'
    if (subfolder / 'summary.json').exists():
        return json.loads((subfolder / 'summary.json').read_text())
    print(f'NOISE_LEVEL_STARTED sigma_ms={level}', flush=True)
    problem = make_problem(grid, data, level, config)
    study = profile_search(problem, config['search'], config['diagnostics'], subfolder)
    return evaluate_level(subfolder, problem, grid, data, level, study, config)


def code_hash() -> str:
    """Bind resumed studies to this independent implementation."""
    digest = hashlib.sha256()
    for path in sorted(ROOT.glob('*.py')):
        digest.update(path.name.encode()); digest.update(path.read_bytes())
    return digest.hexdigest()


def run(config: dict, folder: Path, *, prepare_only: bool = False) -> dict:
    """Never touch earlier runs or input archives; each noise level has its own study."""
    import fcntl
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / '.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError('This Verification_1 run is already active') from exc
        return _run_locked(config, folder, prepare_only=prepare_only)


def _run_locked(config: dict, folder: Path, *, prepare_only: bool = False) -> dict:
    start = time.perf_counter()
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s',
                        handlers=[logging.FileHandler(folder / 'execution.log'), logging.StreamHandler()], force=True)
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    if config['events'] != 100 or config['stations'] != 10 or config['true_velocity_km_s'] != 5.:
        raise ValueError('Verification_1 requires 100 events, ten stations, and synthetic true V=5 km/s')
    settings = config['search']
    if settings['local_polish'] != 'slsqp' or settings['inner_trials'] < 2:
        raise ValueError('Use the declared SLSQP refinement and at least two inner Optuna trials')
    if settings['velocity_bounds_km_s'][0] <= 0 or not settings['velocity_bounds_km_s'][0] < settings['initial_velocity_km_s'] < settings['velocity_bounds_km_s'][1]:
        raise ValueError('Velocity bounds must be positive and contain the independent initial guess')
    provenance = json.loads((ROOT / 'provenance/search_rules.json').read_text())
    if config['search']['spatial_fraction'] != .30 or config['search']['time_fraction'] != .20:
        raise ValueError('This verification preserves the original 30% spatial / 20% time rules')
    identifier = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    manifest = dict(config_id=identifier, code_id=code_hash(), search_provenance=provenance)
    if (folder / 'manifest.json').exists():
        old = json.loads((folder / 'manifest.json').read_text())
        if old != manifest:
            raise ValueError('Configuration or implementation differs from the saved run')
    else:
        (folder / 'manifest.json').write_text(json.dumps(manifest, indent=2))
        (folder / 'configuration.yaml').write_text(yaml.safe_dump(config, sort_keys=False))
        source = folder / 'source_snapshot';source.mkdir()
        for path in ROOT.glob('*.py'):
            shutil.copyfile(path, source / path.name)
        shutil.copytree(ROOT / 'provenance', source / 'provenance')
        shutil.copyfile(Path(config['preprocessing']) / 'config.yaml', folder / 'preprocessing_configuration.yaml')
    inputs = folder / 'synthetic_inputs.hd5'
    if inputs.exists():
        grid, data = load_inputs(inputs)
    else:
        grid = load_grid(Path(config['preprocessing']));data = generate(grid, config)
        save_inputs(inputs, grid, data, config)
    # Truth checks are diagnostic gates ONLY. They never resize regions or change
    # candidates/seeds. The optimization receives the separate Problem object.
    coverage = {}
    for level in config['noise_ms']:
        problem = make_problem(grid, data, level, config)
        coverage[str(level)] = dict(all_true_sources_inside_original_bounds=all(r.contains(h) for r, h in zip(problem.regions, data.truth)),
                                    minimum_search_radius_km=min(r.radius for r in problem.regions),
                                    maximum_search_radius_km=max(r.radius for r in problem.regions))
    audit = dict(**grid.audit, geometry_same_in_all_experiments=True, coverage=coverage,
                 noise_draws_independent_between_levels=True, true_velocity_used_by_optimizer=False,
                 unknowns=401, arrival_measurements=1000, initial_parameterization='one common V=6 km/s guess; no trainable voxel a',
                 source_input_sha256=grid.audit['voxel_sha256'])
    (folder / 'input_audit.json').write_text(json.dumps(audit, indent=2))
    if not all(row['all_true_sources_inside_original_bounds'] for row in coverage.values()):
        raise ValueError('A known synthetic truth is outside declared bounds. No automatic expansion allowed.')
    logging.info('run=%s grid=%s spacing_km=%s events=100 stations=10 unknowns=401 observations=1000', folder, grid.shape, grid.spacing)
    if prepare_only:
        return dict(status='prepared', run=str(folder))
    results = []

    def completed(summary: dict) -> None:
        results.append(summary);results.sort(key=lambda r: config['noise_ms'].index(r['noise_ms']))
        comparison_report(folder, results, config, grid, complete=len(results) == len(config['noise_ms']))
        logging.info('noise=%d ms complete: V=%.9f km/s S=%.9f s/km RMSE=%.6f ms source_mean=%.6f m',
                     summary['noise_ms'], summary['velocity_km_s'], summary['slowness_s_km'], summary['arrival_rmse_ms'], summary['mean_hypocenter_error_m'])

    if config.get('noise_workers', 1) > 1:
        with ProcessPoolExecutor(max_workers=min(config['noise_workers'], len(config['noise_ms'])),
                                 mp_context=multiprocessing.get_context('spawn')) as pool:
            futures = [pool.submit(run_noise_level, config, folder, level, grid, data) for level in config['noise_ms']]
            for future in as_completed(futures):
                completed(future.result())
    else:
        for level in config['noise_ms']:
            completed(run_noise_level(config, folder, level, grid, data))
    unchanged = sha256(Path(config['preprocessing']) / 'voxel_info.hd5') == grid.audit['voxel_sha256']
    if not unchanged:
        raise RuntimeError('Preprocessing geometry changed during this verification')
    verification = dict(passed=all(r['all_sources_within_original_bounds'] for r in results),
                        all_noise_levels_complete=True, preprocessing_unchanged=unchanged,
                        grid_indices_and_coordinates_preserved=True, common_velocity_parameters=1,
                        independent_voxel_parameters=0, number_of_unknowns=401, measurements=1000,
                        wall_s=time.perf_counter() - start)
    (folder / 'verification.json').write_text(json.dumps(verification, indent=2))
    print('\nnoise_ms | V_km/s | S_s/km | error_V_% | mean_hypocenter_error_m | origin_RMSE_ms | arrival_RMSE_ms', flush=True)
    for r in results:
        print(f'{r["noise_ms"]:8d} | {r["velocity_km_s"]:.9f} | {r["slowness_s_km"]:.9f} | '
              f'{r["velocity_error_percent"]:.6g} | {r["mean_hypocenter_error_m"]:.6g} | '
              f'{r["origin_rmse_ms"]:.6g} | {r["arrival_rmse_ms"]:.6g}', flush=True)
    print('VERIFICATION_1_COMPLETE ' + json.dumps(dict(report=str(folder / 'report.html'), **verification)), flush=True)
    return verification


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT / 'config.yaml')
    parser.add_argument('--output', type=Path, help='New directory; existing runs require --resume')
    parser.add_argument('--resume', type=Path)
    parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args(argv)
    try:
        if args.resume and args.output:
            raise ValueError('Use --resume or --output, not both')
        folder = (args.resume or args.output or ROOT / 'results' / datetime.now().strftime('%Y_%m_%d_%H_%M_%S')).resolve()
        if folder.exists() and not args.resume:
            raise FileExistsError('Directory exists; use --resume to preserve this run')
        path = folder / 'configuration.yaml' if args.resume else args.config
        config = yaml.safe_load(path.read_text())
        run(config, folder, prepare_only=args.prepare_only)
        return 0
    except KeyboardInterrupt:
        logging.warning('Stopped. Completed speed evaluations are saved; resume with --resume RUN.')
        return 130
    except Exception:
        logging.exception('Verification_1 failed; previous experiments are untouched')
        return 1


if __name__ == '__main__':
    sys.exit(main())
