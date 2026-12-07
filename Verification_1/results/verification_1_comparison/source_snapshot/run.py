"""Run unchanged Optuna and joint analytic L-BFGS-B on byte-identical inputs."""
from __future__ import annotations

if __package__ in (None, ''):
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
import hashlib
import html
import json
import multiprocessing
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import h5py
import numpy as np
import optuna
import yaml

from Verification_1.data import load_inputs, make_problem, arrivals
from Verification_1.geometry import sha256
from Verification_1.reporting import scalar_metrics, write_csv
from Verification_1.run import code_hash
from Verification_1.comparison.lbfgsb import solve

ROOT = Path(__file__).resolve().parents[1]
COMPARISON = Path(__file__).resolve().parent


def fit_level(source: Path, folder: Path, level: int, config: dict, settings: dict) -> dict:
    """One independent full joint inversion; report truth only after solving."""
    subfolder = folder / 'lbfgsb' / f'noise_{level:03d}_ms';subfolder.mkdir(parents=True, exist_ok=True)
    if (subfolder / 'summary.json').exists():
        return json.loads((subfolder / 'summary.json').read_text())
    grid, data = load_inputs(source / 'synthetic_inputs.hd5')
    problem = make_problem(grid, data, level, config)
    result, hypotheses, history = solve(problem, config['search'], settings, subfolder, level)
    summary = scalar_metrics(problem, hypotheses, result.x[-1], data, level, config)
    projected = result.jac.copy()
    variables = result.x[:-1];gradient = projected[:-1]
    gradient[(variables <= -1 + 1e-10) & (gradient > 0)] = 0
    gradient[(variables >= 1 - 1e-10) & (gradient < 0)] = 0
    low, high = config['search']['velocity_bounds_km_s']
    if (result.x[-1] <= low + 1e-10 and projected[-1] > 0) or (result.x[-1] >= high - 1e-10 and projected[-1] < 0):
        projected[-1] = 0
    summary.update(method='L-BFGS-B joint 401 unknowns', wall_s=result.wall_s, cpu_s=result.cpu_s,
                   iterations=int(result.nit), evaluations=int(result.nfev), success=bool(result.success),
                   termination=str(result.message), status=int(result.status), analytic_gradients=True,
                   projected_gradient_infinity_norm=float(np.max(abs(projected))),
                   solver_objective_sse_s2=float(result.fun), objective_calls_including_progress=result.objective_calls_including_progress,
                   seed=config['search']['seed'], stochastic_search=False,
                   timing_scope='full minimize including progress callbacks; excludes final reporting')
    predicted = arrivals(hypotheses, problem.stations, result.x[-1])
    with h5py.File(subfolder / 'result.hd5', 'w') as handle:
        for key, value in dict(estimated_hypotheses=hypotheses, true_hypotheses=data.truth,
                               latent_parameters=result.x, gradient=result.jac,
                               predicted_arrivals_s=predicted, observed_arrivals_s=problem.observed,
                               velocity_km_s=np.full(grid.shape, result.x[-1]),
                               slowness_s_km=np.full(grid.shape, 1 / result.x[-1])).items():
            handle.create_dataset(key, data=value, compression='gzip')
        handle.attrs.update(metrics_json=json.dumps(summary), independent_velocity_parameters=1, unknowns=401)
    write_csv(subfolder / 'history.csv', history)
    (subfolder / 'summary.json').write_text(json.dumps(summary, indent=2))
    print('LBFGSB_LEVEL_COMPLETE ' + json.dumps(summary), flush=True)
    return summary


def optuna_time(source: Path, level: int) -> float:
    """Full outer-study duration from its persisted start/completion timestamps."""
    study = optuna.load_study(study_name='common_velocity', storage='sqlite:///' + str((source / f'noise_{level:03d}_ms/optuna.sqlite3').resolve()))
    trials = study.get_trials(states=(optuna.trial.TrialState.COMPLETE,))
    return (max(t.datetime_complete for t in trials) - min(t.datetime_start for t in trials)).total_seconds()


def reports(source: Path, folder: Path, config: dict, summaries: list[dict]) -> list[dict]:
    """Five comparison rows plus all 500 true/estimated event solutions side by side."""
    grid, data = load_inputs(source / 'synthetic_inputs.hd5')
    rows = [];events = [];picks = []
    for lbfgsb in sorted(summaries, key=lambda x: config['noise_ms'].index(x['noise_ms'])):
        level = lbfgsb['noise_ms'];sub = source / f'noise_{level:03d}_ms'
        optimum = json.loads((sub / 'summary.json').read_text())
        wall_optuna = optuna_time(source, level)
        row = dict(noise_ms=level)
        for key in ('velocity_km_s', 'slowness_s_km', 'velocity_error_percent', 'slowness_error_percent',
                    'mean_hypocenter_error_m', 'median_hypocenter_error_m', 'max_hypocenter_error_m',
                    'origin_rmse_ms', 'mean_absolute_origin_error_ms', 'arrival_rmse_ms', 'total_loss_s2'):
            row['optuna_' + key] = optimum[key];row['lbfgsb_' + key] = lbfgsb[key]
        row.update(optuna_wall_s=wall_optuna, lbfgsb_wall_s=lbfgsb['wall_s'],
                   speedup_optuna_over_lbfgsb=wall_optuna / lbfgsb['wall_s'],
                   lbfgsb_success=lbfgsb['success'], lbfgsb_iterations=lbfgsb['iterations'],
                   lbfgsb_projected_gradient_infinity_norm=lbfgsb['projected_gradient_infinity_norm'],
                   lbfgsb_termination=lbfgsb['termination'],
                   optuna_velocity_evaluations=optimum['evaluations'])
        with h5py.File(sub / 'result.hd5') as handle:
            h_opt = handle['estimated_hypotheses'][:];pred_opt = handle['predicted_arrivals_s'][:]
        with h5py.File(folder / f'lbfgsb/noise_{level:03d}_ms/result.hd5') as handle:
            h_lb = handle['estimated_hypotheses'][:];pred_lb = handle['predicted_arrivals_s'][:]
        row['mean_source_disagreement_m'] = float(1000 * np.linalg.norm(h_opt[:, :3] - h_lb[:, :3], axis=1).mean())
        rows.append(row)
        problem = make_problem(grid, data, level, config)
        for i, event_id in enumerate(problem.event_ids):
            e = dict(noise_ms=level, event_id=event_id)
            for axis, key in enumerate(('X', 'Y', 'Z', 'T0')):
                e[key + '_true'] = float(data.truth[i, axis]);e[key + '_initial'] = float(problem.initial[i, axis])
                e[key + '_optuna'] = float(h_opt[i, axis]);e[key + '_lbfgsb'] = float(h_lb[i, axis])
            e.update(optuna_hypocenter_error_m=float(1000 * np.linalg.norm(h_opt[i, :3] - data.truth[i, :3])),
                     lbfgsb_hypocenter_error_m=float(1000 * np.linalg.norm(h_lb[i, :3] - data.truth[i, :3])),
                     optuna_origin_error_s=float(h_opt[i, 3] - data.truth[i, 3]),
                     lbfgsb_origin_error_s=float(h_lb[i, 3] - data.truth[i, 3]),
                     search_radius_km=problem.regions[i].radius,
                     time_lower_s=problem.regions[i].time_lower, time_upper_s=problem.regions[i].time_upper)
            events.append(e);print('EVENT_COMPARISON ' + json.dumps(e), flush=True)
            for j, station in enumerate(problem.station_ids):
                picks.append(dict(noise_ms=level, event_id=event_id, station=station, observed_s=problem.observed[i, j],
                                  predicted_optuna_s=pred_opt[i, j], predicted_lbfgsb_s=pred_lb[i, j],
                                  residual_optuna_s=pred_opt[i, j] - problem.observed[i, j],
                                  residual_lbfgsb_s=pred_lb[i, j] - problem.observed[i, j]))
    write_csv(folder / 'comparison.csv', rows);write_csv(folder / 'event_comparison.csv', events)
    write_csv(folder / 'arrival_comparison.csv', picks)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), constrained_layout=True)
    x = [r['noise_ms'] for r in rows]
    for method, label, style in [('optuna', 'Optuna + inner SLSQP', 'o-'), ('lbfgsb', 'Joint L-BFGS-B', 's--')]:
        for ax, key, title in zip(axes.flat,
                ('velocity_km_s', 'velocity_error_percent', 'mean_hypocenter_error_m', 'origin_rmse_ms', 'arrival_rmse_ms', 'wall_s'),
                ('Common velocity (km/s)', 'Velocity error (%)', 'Mean hypocenter error (m)', 'Origin-time RMSE (ms)', 'Arrival RMSE (ms)', 'Optimization wall time (s)')):
            ax.plot(x, [r[method + '_' + key] for r in rows], style, label=label)
            ax.set_xlabel('Gaussian pick noise sigma (ms)');ax.set_ylabel(title);ax.grid(alpha=.3)
    axes[0, 0].axhline(5., color='k', linestyle=':');axes[1, 2].set_yscale('log');axes[0, 0].legend()
    fig.savefig(folder / 'comparison.png', dpi=160);plt.close(fig)
    columns = [('velocity_km_s', 'V (km/s)'), ('slowness_s_km', 'S (s/km)'), ('velocity_error_percent', 'Σφάλμα V (%)'),
               ('mean_hypocenter_error_m', 'Μέσο σφάλμα εστίας (m)'), ('origin_rmse_ms', 'RMSE t₀ (ms)'),
               ('arrival_rmse_ms', 'Arrival RMSE (ms)'), ('wall_s', 'Χρόνος (s)')]
    body = ['<!doctype html><html lang="el"><meta charset="utf-8"><title>Verification 1 — σύγκριση</title>',
            '<style>body{font:15px/1.5 system-ui;margin:30px;padding:10px}table{border-collapse:collapse}td,th{padding:9px;border:1px solid #ccc;text-align:right}img{max-width:100%}details{margin-top:20px}</style>',
            '<h1>Verification 1 — Optuna και L-BFGS-B</h1>',
            '<p>Ακριβώς τα ίδια 100 events, 10 σταθμοί, θορυβώδεις αφίξεις, αρχικές εκτιμήσεις, seed και αρχικές σφαίρες/χρονικά όρια. 401 άγνωστοι και μία κοινή V/S για όλα τα voxels. Η αλήθεια χρησιμοποιείται μόνο στην παραγωγή δεδομένων και στην αξιολόγηση.</p>',
            '<p>Η αρχική Optuna εκτέλεση διατηρήθηκε αυτούσια: εξωτερικό TPE για V, εσωτερικό TPE και SLSQP για τις πηγές. Η δεύτερη μέθοδος είναι κοινή L-BFGS-B σε 401 μεταβλητές, με αναλυτικές παραγώγους και ακριβή αλλαγή μεταβλητών που διατηρεί τις αρχικές σφαίρες και τα φυσικά όρια. Δεν χρησιμοποιείται adjoint, finite-difference gradient ή πρόσθετος όρος penalty στο loss.</p>',
            '<p>Και οι δύο εκτελέσεις χρησιμοποιούν τον ίδιο αριθμό ανεξάρτητων διεργασιών ανά επίπεδο θορύβου και ένα BLAS/OpenMP thread ανά διεργασία. Οι μέθοδοι εκτελέστηκαν διαδοχικά. Οι χρόνοι Optuna προκύπτουν από τα αποθηκευμένα timestamps πρώτου/τελευταίου ολοκληρωμένου outer trial· οι χρόνοι L-BFGS-B περιλαμβάνουν ολόκληρη τη minimize και τα callbacks. Η παραγωγή συγκριτικών πινάκων/διαγραμμάτων εξαιρείται και από τις δύο.</p>',
            '<table><tr><th rowspan="2">Θόρυβος (ms)</th>' + ''.join('<th colspan="2">' + label + '</th>' for _, label in columns) + '<th rowspan="2">Επιτάχυνση</th></tr>',
            '<tr>' + '<th>Optuna</th><th>L-BFGS-B</th>' * len(columns) + '</tr>']
    for r in rows:
        cells = ''.join(f'<td>{r[method + "_" + key]:.8g}</td>' for key, _ in columns for method in ('optuna', 'lbfgsb'))
        body.append(f'<tr><td>{r["noise_ms"]}</td>{cells}<td>{r["speedup_optuna_over_lbfgsb"]:.2f}×</td></tr>')
    body += ['</table><img src="comparison.png">', '<h2>Σύγκλιση και ερμηνεία</h2>']
    for r in rows:
        body.append(f'<p>Θόρυβος {r["noise_ms"]} ms: L-BFGS-B success={r["lbfgsb_success"]}, iterations={r["lbfgsb_iterations"]}, '
                    f'projected gradient ∞-norm={r["lbfgsb_projected_gradient_infinity_norm"]:.6g}, '
                    f'τερματισμός: {html.escape(r["lbfgsb_termination"])}. Μέση διαφορά θέσεων μεταξύ μεθόδων: {r["mean_source_disagreement_m"]:.6g} m.</p>')
    body += ['<p>Η σύγκριση αφορά ένα seed και μία πραγματοποίηση ανά επίπεδο. Η συμφωνία των αποτελεσμάτων και η επιτυχής αριθμητική σύγκλιση αποτελούν ενδείξεις σταθερότητας, όχι στατιστική απόδειξη ανωτερότητας σε όλες τις γεωμετρίες. Μικρότερο arrival loss δεν εγγυάται μικρότερο πραγματικό σφάλμα υποκέντρου. Οι αλγόριθμοι έχουν διαφορετικούς προϋπολογισμούς και κριτήρια τερματισμού, τα οποία διατηρούνται στα configuration.</p>',
             '<p><a href="comparison.csv">Πλήρης συγκεντρωτικός πίνακας</a> · <a href="event_comparison.csv">Όλες οι πραγματικές/υπολογισμένες θέσεις και χρόνοι</a> · <a href="arrival_comparison.csv">Όλες οι αφίξεις ανά μέθοδο</a></p>']
    for level in config['noise_ms']:
        body.append(f'<details><summary>Και τα 100 events — {level} ms</summary><table><tr><th>Event</th><th>Πραγματικά X,Y,Z,t₀</th><th>Optuna X,Y,Z,t₀</th><th>L-BFGS-B X,Y,Z,t₀</th><th>Σφάλμα εστίας Optuna/L-BFGS-B (m)</th></tr>')
        for e in events:
            if e['noise_ms'] != level:
                continue
            coords = ['; '.join(f'{e[key + "_" + method]:.9g}' for key in ('X', 'Y', 'Z', 'T0')) for method in ('true', 'optuna', 'lbfgsb')]
            body.append('<tr><td>' + e['event_id'] + '</td>' + ''.join('<td>' + item + '</td>' for item in coords)
                        + f'<td>{e["optuna_hypocenter_error_m"]:.6g} / {e["lbfgsb_hypocenter_error_m"]:.6g}</td></tr>')
        body.append('</table></details>')
    body.append('</html>');(folder / 'report.html').write_text('\n'.join(body), encoding='utf-8')
    (folder / 'summary.json').write_text(json.dumps(dict(results=rows, optuna_run=str(source), comparison_run=str(folder)), indent=2))
    print('\nnoise_ms | V Optuna / L-BFGS-B | source error m Optuna / L-BFGS-B | origin RMSE ms Optuna / L-BFGS-B | wall s Optuna / L-BFGS-B', flush=True)
    for r in rows:
        print(f'{r["noise_ms"]:8d} | {r["optuna_velocity_km_s"]:.9f} / {r["lbfgsb_velocity_km_s"]:.9f} | '
              f'{r["optuna_mean_hypocenter_error_m"]:.6g} / {r["lbfgsb_mean_hypocenter_error_m"]:.6g} | '
              f'{r["optuna_origin_rmse_ms"]:.6g} / {r["lbfgsb_origin_rmse_ms"]:.6g} | '
              f'{r["optuna_wall_s"]:.3f} / {r["lbfgsb_wall_s"]:.3f}', flush=True)
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--optuna-run', type=Path, help='Reuse an unchanged completed five-level Optuna run')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--resume', type=Path)
    args = parser.parse_args(argv)
    try:
        os.environ.setdefault('MPLCONFIGDIR', '/tmp/earthgreen_verification_1_matplotlib')
        # These settings are inherited before either method's worker imports NumPy.
        for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
            os.environ[key] = '1'
        optuna.logging.set_verbosity(optuna.logging.ERROR)
        folder = (args.resume or args.output or ROOT / 'results' / datetime.now().strftime('%Y_%m_%d_%H_%M_%S_COMPARISON')).resolve()
        if folder.exists() and not args.resume:
            raise FileExistsError('Comparison folder exists; use --resume')
        folder.mkdir(parents=True, exist_ok=True)
        old = json.loads((folder / 'manifest.json').read_text()) if args.resume else None
        source = (Path(old['optuna_run']) if old else args.optuna_run.resolve() if args.optuna_run else folder / 'optuna')
        if not source.exists():
            subprocess.run([sys.executable, '-u', str(ROOT / 'run.py'), '--output', str(source)], check=True)
        if not (source / 'verification.json').exists():
            raise ValueError('Complete the unchanged five-level Optuna run before the timed L-BFGS-B comparison')
        config = yaml.safe_load((source / 'configuration.yaml').read_text())
        settings = yaml.safe_load((COMPARISON / 'config.yaml').read_text())
        optuna_manifest = json.loads((source / 'manifest.json').read_text())
        if optuna_manifest['code_id'] != code_hash():
            raise ValueError('The original Optuna code differs from its stored implementation')
        checksum = sha256(source / 'synthetic_inputs.hd5')
        manifest = dict(optuna_run=str(source), input_sha256=checksum, noise_workers=config['noise_workers'],
                        data_seed=config['seed'], search_seed=config['search']['seed'], lbfgsb=settings,
                        optuna_implementation_unchanged=True)
        if old is not None and old != manifest:
            raise ValueError('Comparison inputs/settings changed')
        (folder / 'manifest.json').write_text(json.dumps(manifest, indent=2))
        (folder / 'lbfgsb_configuration.yaml').write_text(yaml.safe_dump(settings, sort_keys=False))
        if not (folder / 'configuration.yaml').exists():
            shutil.copyfile(source / 'configuration.yaml', folder / 'configuration.yaml')
        snapshot = folder / 'source_snapshot'
        if not snapshot.exists():
            snapshot.mkdir()
            for path in COMPARISON.glob('*.py'):
                shutil.copyfile(path, snapshot / path.name)
        if not (folder / 'synthetic_inputs.hd5').exists():
            shutil.copyfile(source / 'synthetic_inputs.hd5', folder / 'synthetic_inputs.hd5')
        if sha256(folder / 'synthetic_inputs.hd5') != checksum:
            raise ValueError('Comparison observations are not byte-identical to the Optuna input')
        results = []
        with ProcessPoolExecutor(max_workers=min(config['noise_workers'], 5), mp_context=multiprocessing.get_context('spawn')) as pool:
            futures = [pool.submit(fit_level, source, folder, level, config, settings) for level in config['noise_ms']]
            for future in as_completed(futures):
                results.append(future.result())
        rows = reports(source, folder, config, results)
        verification = dict(passed=all(r['lbfgsb_success'] for r in rows), levels=len(rows), unknowns=401,
                            common_slowness_parameters=1, independent_voxel_parameters=0,
                            analytic_derivatives=True, adjoint_used=False, finite_difference_gradients_used=False,
                            original_optuna_unchanged=code_hash() == optuna_manifest['code_id'],
                            byte_identical_inputs=checksum == sha256(folder / 'synthetic_inputs.hd5'),
                            same_bounds=True, same_initial_hypotheses=True, same_initial_velocity=True,
                            same_parallel_noise_workers=config['noise_workers'],
                            timing='sequential methods, same parallel-noise workers; outer-study timestamps vs full joint minimize, final reporting excluded')
        (folder / 'verification.json').write_text(json.dumps(verification, indent=2))
        print('COMPARISON_COMPLETE ' + json.dumps(dict(report=str(folder / 'report.html'), **verification)), flush=True)
        return 0 if verification['passed'] else 2
    except KeyboardInterrupt:
        print('Stopped; completed noise levels are retained. Use --resume COMPARISON_RUN.', flush=True)
        return 130
    except Exception:
        import traceback
        traceback.print_exc()
        return 1


if __name__ == '__main__':
    sys.exit(main())
