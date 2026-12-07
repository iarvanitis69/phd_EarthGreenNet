"""Truth-based evaluation is performed AFTER objective evaluations are finished."""
from __future__ import annotations

import csv
import html
import json
from pathlib import Path

import h5py
import numpy as np
import optuna

from .data import Problem, SyntheticData, arrivals
from .geometry import Grid
from .optimization import residual_and_jacobian


def write_csv(path: Path, rows: list[dict]) -> None:
    """Write stable readable tables in addition to the complete HDF5 archive."""
    if not rows:
        return
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)


def scalar_metrics(problem: Problem, hypotheses: np.ndarray, velocity: float,
                   data: SyntheticData, level: int, config: dict) -> dict:
    """Explicit SSE and per-pick RMSE; source errors are Euclidean distances."""
    residual = arrivals(hypotheses, problem.stations, velocity) - problem.observed
    source_error = 1000 * np.linalg.norm(hypotheses[:, :3] - data.truth[:, :3], axis=1)
    origin_error = hypotheses[:, 3] - data.truth[:, 3]
    truth_v = config['true_velocity_km_s']
    return dict(noise_ms=level, velocity_km_s=float(velocity), slowness_s_km=float(1 / velocity),
                velocity_error_percent=float(100 * abs(velocity - truth_v) / truth_v),
                slowness_error_percent=float(100 * abs(1 / velocity - 1 / truth_v) / (1 / truth_v)),
                total_loss_s2=float(np.sum(residual**2)), arrival_rmse_ms=float(1000 * np.sqrt(np.mean(residual**2))),
                arrival_mae_ms=float(1000 * np.mean(abs(residual))),
                mean_hypocenter_error_m=float(np.mean(source_error)), median_hypocenter_error_m=float(np.median(source_error)),
                max_hypocenter_error_m=float(np.max(source_error)),
                mean_absolute_origin_error_ms=float(1000 * np.mean(abs(origin_error))),
                origin_rmse_ms=float(1000 * np.sqrt(np.mean(origin_error**2))),
                samples=int(residual.size), unknowns=4 * len(hypotheses) + 1,
                all_sources_within_original_bounds=all(r.contains(h) for r, h in zip(problem.regions, hypotheses)))


def evaluate_level(folder: Path, problem: Problem, grid: Grid, data: SyntheticData,
                   level: int, study: optuna.Study, config: dict) -> dict:
    """Export every evaluated speed and every event, including the actual truth."""
    profile, event_rows, pick_rows = [], [], []
    completed = study.get_trials(states=(optuna.trial.TrialState.COMPLETE,))
    hypotheses = None
    evaluations = []
    for trial in completed:
        with h5py.File(folder / trial.user_attrs['file'], 'r') as handle:
            h = handle['hypotheses'][:];predicted = handle['predicted_arrivals_s'][:]
            elapsed = float(handle.attrs['wall_s'])
            success = handle['inner_optimizer_success'][:]
        velocity = trial.params['V']
        metrics = scalar_metrics(problem, h, velocity, data, level, config)
        metrics.update(trial=trial.number, wall_s=elapsed, phase=trial.user_attrs.get('phase', 'tpe'),
                       local_unsuccessful_proposals=int((~success).sum()))
        profile.append(metrics);evaluations.append(h)
        if trial.number == study.best_trial.number:
            hypotheses = h;best_metrics = metrics.copy()
        for i, event_id in enumerate(problem.event_ids):
            region = problem.regions[i]
            row = dict(trial=trial.number, V_km_s=velocity, event_id=event_id)
            for axis, key in enumerate(('X', 'Y', 'Z', 'T0')):
                row[key + '_true'] = float(data.truth[i, axis])
                row[key + '_estimated'] = float(h[i, axis])
                row[key + '_initial'] = float(problem.initial[i, axis])
            row.update(hypocenter_error_m=float(1000 * np.linalg.norm(h[i, :3] - data.truth[i, :3])),
                       origin_error_s=float(h[i, 3] - data.truth[i, 3]),
                       search_radius_km=region.radius, time_lower_s=region.time_lower, time_upper_s=region.time_upper)
            for axis, key in enumerate(('X', 'Y', 'Z')):
                row[key + '_domain_lower'] = region.lower[axis]
                row[key + '_domain_upper'] = region.upper[axis]
            event_rows.append(row)
            for j, station_id in enumerate(problem.station_ids):
                pick_rows.append(dict(trial=trial.number, event_id=event_id, station_id=station_id,
                                      station_X=problem.stations[j, 0], station_Y=problem.stations[j, 1],
                                      station_Z=problem.stations[j, 2], observed_s=problem.observed[i, j],
                                      predicted_s=predicted[i, j], exact_s=data.exact[i, j],
                                      residual_s=predicted[i, j] - problem.observed[i, j],
                                      travel_time_s=predicted[i, j] - h[i, 3]))
    if hypotheses is None:
        raise RuntimeError('No complete velocity evaluation')
    write_csv(folder / 'velocity_profile.csv', profile)
    write_csv(folder / 'all_trial_events.csv', event_rows)
    write_csv(folder / 'all_trial_arrivals.csv', pick_rows)
    write_csv(folder / 'best_events.csv', [r for r in event_rows if r['trial'] == study.best_trial.number])
    write_csv(folder / 'best_arrivals.csv', [r for r in pick_rows if r['trial'] == study.best_trial.number])
    best_events = [r for r in event_rows if r['trial'] == study.best_trial.number]
    print('NOISE_LEVEL_RESULT ' + json.dumps(dict(noise_ms=level, **{k: best_metrics[k] for k in
          ('velocity_km_s', 'slowness_s_km', 'total_loss_s2', 'arrival_rmse_ms', 'mean_hypocenter_error_m', 'origin_rmse_ms')})), flush=True)
    for row in best_events:
        print('EVENT_RESULT ' + json.dumps(dict(noise_ms=level, **row)), flush=True)
    event_html = ['<!doctype html><html lang="el"><meta charset="utf-8"><title>Events</title>',
                  '<style>body{font:15px system-ui}table{border-collapse:collapse}td,th{padding:7px;border:1px solid #ccc}</style>',
                  f'<h1>100 events — θόρυβος {level} ms</h1>',
                  f'<p>Κοινή V={study.best_params["V"]:.10g} km/s, S={1/study.best_params["V"]:.10g} s/km.</p>',
                  '<p>Συντεταγμένες σε km, χρόνοι σε s. X Ανατολή, Y Βορράς, Z επάνω.</p><table><tr>']
    keys = ['event_id'] + [name for key in ('X', 'Y', 'Z', 'T0') for name in (key + '_true', key + '_estimated')] + ['hypocenter_error_m', 'origin_error_s']
    event_html.append(''.join('<th>' + html.escape(k) + '</th>' for k in keys) + '</tr>')
    for row in best_events:
        event_html.append('<tr>' + ''.join('<td>' + (f'{row[k]:.9g}' if isinstance(row[k], (float, np.floating)) else html.escape(str(row[k]))) + '</td>' for k in keys) + '</tr>')
    event_html.append('</table><p><a href="best_events.csv">Πλήρης CSV με όρια</a> · <a href="best_arrivals.csv">Όλες οι αφίξεις ανά σταθμό</a></p></html>')
    (folder / 'events.html').write_text('\n'.join(event_html), encoding='utf-8')
    near_settings = config['diagnostics']
    minimum = study.best_value
    delta = max(near_settings['near_equivalent_relative_loss'] * minimum,
                problem.observed.size * (near_settings['near_equivalent_arrival_tolerance_ms'] / 1000)**2)
    near = [r for r in profile if r['total_loss_s2'] <= minimum + delta]
    # Known synthetic noise is used only for this post-fit diagnostic, never to
    # propose speed/source candidates or evaluate the optimization objective.
    likelihood_delta = near_settings['profile_likelihood_delta_chi2'] * (level / 1000)**2
    likelihood = [r for r in profile if r['total_loss_s2'] <= minimum + likelihood_delta + 1e-14]
    singular_information = []
    for h, observed in zip(hypotheses, problem.observed):
        _, nuisance_jac = residual_and_jacobian(h, problem.stations, observed, study.best_params['V'])
        dv = -np.linalg.norm(h[:3] - problem.stations, axis=1) / study.best_params['V']**2
        projected = dv - nuisance_jac @ np.linalg.lstsq(nuisance_jac, dv, rcond=None)[0]
        singular_information.append(float(projected @ projected))
    speed_information = sum(singular_information)
    best_metrics.update(evaluations=len(completed), total_wall_s=sum(r['wall_s'] for r in profile),
                        profiled_velocity_information=speed_information,
                        approximate_velocity_standard_error_km_s=(level / 1000 / np.sqrt(speed_information)
                                                                  if speed_information > 0 else None),
                        near_equivalent_delta_sse_s2=delta,
                        near_equivalent_sampled_velocity_range_km_s=[min(r['velocity_km_s'] for r in near), max(r['velocity_km_s'] for r in near)],
                        near_equivalent_sample_count=len(near),
                        likelihood_delta_sse_s2=likelihood_delta,
                        approximate_lr_sampled_velocity_range_km_s=[min(r['velocity_km_s'] for r in likelihood), max(r['velocity_km_s'] for r in likelihood)],
                        caveat='Profile ranges describe evaluated candidates only. Approximate LR and local curvature do not prove global uniqueness; finite TPE budgets and local constrained source fits apply.')
    with h5py.File(folder / 'result.hd5', 'w') as handle:
        handle.attrs.update(velocity_km_s=study.best_params['V'], slowness_s_km=1 / study.best_params['V'],
                            metrics_json=json.dumps(best_metrics), independent_velocity_parameters=1)
        handle.create_dataset('estimated_hypotheses', data=hypotheses)
        handle.create_dataset('true_hypotheses', data=data.truth)
        handle.create_dataset('velocity_km_s', data=np.full(grid.shape, study.best_params['V']), compression='gzip')
        handle.create_dataset('slowness_s_km', data=np.full(grid.shape, 1 / study.best_params['V']), compression='gzip')
        handle.create_dataset('predicted_arrivals_s', data=arrivals(hypotheses, problem.stations, study.best_params['V']))
        handle.create_dataset('observed_arrivals_s', data=problem.observed)
    (folder / 'summary.json').write_text(json.dumps(best_metrics, indent=2))
    return best_metrics


def comparison_report(folder: Path, summaries: list[dict], config: dict, grid: Grid,
                      *, complete: bool) -> None:
    """Standalone figures and Greek HTML with current completed noise levels."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    write_csv(folder / 'comparison.csv', summaries)
    (folder / 'summary.json').write_text(json.dumps(dict(complete=complete, results=summaries,
                                                       grid=grid.audit, config=config), indent=2))
    if not summaries:
        return
    x = [r['noise_ms'] for r in summaries]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), constrained_layout=True)
    axes[0, 0].plot(x, [r['velocity_km_s'] for r in summaries], 'o-', label='Estimated')
    axes[0, 0].axhline(config['true_velocity_km_s'], color='k', linestyle='--', label='True 5 km/s')
    axes[0, 0].set_ylabel('Common velocity (km/s)');axes[0, 0].legend()
    for key in ('velocity', 'slowness'):
        axes[0, 1].plot(x, [r[key + '_error_percent'] for r in summaries], 'o-', label=key)
    axes[0, 1].set_ylabel('Relative absolute error (%)');axes[0, 1].legend()
    axes[0, 2].plot(x, [r['mean_hypocenter_error_m'] for r in summaries], 'o-', label='Mean')
    axes[0, 2].plot(x, [r['median_hypocenter_error_m'] for r in summaries], 'o-', label='Median')
    axes[0, 2].set_ylabel('Hypocenter error (m)');axes[0, 2].legend()
    axes[1, 0].plot(x, [r['origin_rmse_ms'] for r in summaries], 'o-');axes[1, 0].set_ylabel('Origin-time error RMSE (ms)')
    axes[1, 1].plot(x, [r['arrival_rmse_ms'] for r in summaries], 'o-');axes[1, 1].plot(x, x, '--', label='Input sigma')
    axes[1, 1].set_ylabel('Arrival RMSE (ms)');axes[1, 1].legend()
    axes[1, 2].plot(x, [r['total_loss_s2'] for r in summaries], 'o-');axes[1, 2].set_ylabel('Total SSE (s²)')
    for ax in axes.flat:
        ax.set_xlabel('Gaussian pick noise sigma (ms)');ax.grid(alpha=.3)
    fig.savefig(folder / 'comparison.png', dpi=160);plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True)
    for r in summaries:
        sub = folder / f'noise_{r["noise_ms"]:03d}_ms'
        with (sub / 'velocity_profile.csv').open() as stream:
            points = list(csv.DictReader(stream))
        points.sort(key=lambda t: float(t['velocity_km_s']))
        v = np.asarray([float(t['velocity_km_s']) for t in points]);loss = np.asarray([float(t['total_loss_s2']) for t in points])
        axes[0].semilogy(v, np.maximum(loss, 1e-20), '.-', label=f'{r["noise_ms"]} ms')
        mask = abs(v - r['velocity_km_s']) < .15
        axes[1].plot(v[mask], loss[mask] - r['total_loss_s2'], '.-', label=f'{r["noise_ms"]} ms')
    for ax in axes:
        ax.set_xlabel('Common velocity (km/s)');ax.legend();ax.grid(alpha=.3)
        ax.axvline(config['true_velocity_km_s'], color='k', linestyle='--')
    axes[0].set_ylabel('Total profiled SSE (s²)');axes[1].set_ylabel('SSE - minimum (s²)')
    fig.savefig(folder / 'velocity_profiles.png', dpi=160);plt.close(fig)
    columns = [('noise_ms', 'Θόρυβος (ms)'), ('velocity_km_s', 'V (km/s)'), ('slowness_s_km', 'S (s/km)'),
               ('velocity_error_percent', 'Σφάλμα V (%)'), ('slowness_error_percent', 'Σφάλμα S (%)'),
               ('mean_hypocenter_error_m', 'Μέσο σφάλμα εστίας (m)'), ('origin_rmse_ms', 'RMSE t₀ (ms)'),
               ('arrival_rmse_ms', 'Arrival RMSE (ms)'), ('total_loss_s2', 'Συνολικό SSE (s²)')]
    body = ['<!doctype html><html lang="el"><meta charset="utf-8"><title>Verification 1</title>',
            '<style>body{font:16px/1.5 system-ui;margin:30px auto;max-width:1450px;padding:20px}table{border-collapse:collapse;width:100%}td,th{padding:9px;border-bottom:1px solid #ccc;text-align:right}img{max-width:100%}pre{white-space:pre-wrap}</style>',
            '<h1>Verification 1 — Κοινή άγνωστη ταχύτητα ομογενούς μέσου</h1>',
            '<p>Κατάσταση: ' + ('ολοκληρώθηκαν όλα τα επίπεδα θορύβου.' if complete else 'η εκτέλεση συνεχίζεται.') + '</p>',
            f'<p>100 events × 10 σταθμοί = 1.000 αφίξεις. 401 άγνωστοι: 400 παράμετροι χωροχρόνου και μία κοινή ταχύτητα. Πλέγμα {grid.shape}, διαστάσεις voxels {grid.spacing.tolist()} km. X προς Ανατολή, Y προς Βορρά, Z προς τα επάνω.</p>',
            '<p>Σταθερή γεωμετρία και αρχικές εκτιμήσεις σε όλες τις περιπτώσεις· ανεξάρτητες Gaussian ολισθήσεις ανά άφιξη και επίπεδο. Οι σταθμοί είναι δέκα σταθερές συνθετικές θέσεις στην επιφάνεια, εντός του πραγματικού πλέγματος. Οι αρχικές εκτιμήσεις απέχουν έως 350 m ανά άξονα και 30 ms από την αλήθεια.</p>',
            '<p>Όρια από τον προηγούμενο κώδικα: R=0,30×min‖σταθμός−αρχική εστία‖, Δt=0,20×|πρώτη παρατηρούμενη άφιξη−αρχικό t₀|. Σφαίρα περιορισμένη στα πραγματικά όρια και βάθη. Τα όρια παραμένουν σταθερά για όλες τις ταχύτητες του ίδιου πειράματος. Ο χρονικός κανόνας εξαρτάται από τις θορυβώδεις παρατηρήσεις, όπως και προηγουμένως.</p>',
            '<p>Μέθοδος: εξωτερικό Optuna TPE για V, ανεξάρτητα εσωτερικά Optuna studies ανά event και ταχύτητα, με ρητή constrained least-squares βελτίωση SLSQP κάθε πρότασης. Ίδιος προϋπολογισμός και ίδιες ανοχές σε κάθε ταχύτητα. Πρόσθετες παραβολικές προτάσεις και κοντινές διαγνωστικές ταχύτητες προκύπτουν μόνο από το παρατηρούμενο profile loss και αξιολογούνται επίσης ως Optuna trials. Η αλήθεια χρησιμοποιείται μόνο στην παραγωγή δεδομένων και στους παρακάτω δείκτες.</p>',
            '<p>Loss=Σ<sub>E,s</sub>(t₀,E+‖xE−xs‖/V−tobs,E,s)². RMSE=√(Loss/1000). Σφάλμα V=100|Vest−Vtrue|/Vtrue· σφάλμα S=100|1/Vest−1/Vtrue|/(1/Vtrue). Σφάλμα υποκέντρου=1000‖xest−xtrue‖ σε μέτρα.</p>',
            '<table><tr>' + ''.join('<th>' + label + '</th>' for _, label in columns) + '</tr>']
    for r in summaries:
        body.append('<tr>' + ''.join(f'<td>{r[key]:.7g}</td>' for key, _ in columns) + '</tr>')
    body += ['</table><img src="comparison.png"><img src="velocity_profiles.png">', '<h2>Σχεδόν ισοδύναμες ταχύτητες</h2>']
    for r in summaries:
        v0, v1 = r['near_equivalent_sampled_velocity_range_km_s']
        l0, l1 = r['approximate_lr_sampled_velocity_range_km_s']
        body.append(f'<p>Θόρυβος {r["noise_ms"]} ms: εξετασμένες ταχύτητες {v0:.8g}–{v1:.8g} km/s έχουν ΔSSE≤{r["near_equivalent_delta_sse_s2"]:.6g} s². '
                    f'Προσεγγιστικό διαγνωστικό likelihood-ratio: {l0:.8g}–{l1:.8g} km/s. '
                    f'<a href="noise_{r["noise_ms"]:03d}_ms/events.html">Πραγματικές και υπολογισμένες τιμές 100 events</a> · '
                    f'<a href="noise_{r["noise_ms"]:03d}_ms/summary.json">Λεπτομέρειες</a>.</p>')
    body += ['<p>Το όριο σχεδόν ισοδύναμου loss είναι max(1% του ελάχιστου SSE, 1000×(0,1 ms)²). Τα εύρη αφορούν τις ταχύτητες που πράγματι εξετάστηκαν, όχι ακριβή διαστήματα εμπιστοσύνης. Το δεύτερο διαγνωστικό χρησιμοποιεί ΔSSE≤3,841459σ² μετά την εκτίμηση. Οι ενεργοί περιορισμοί, οι τοπικές εσωτερικές λύσεις και ο πεπερασμένος προϋπολογισμός δεν επιτρέπουν απόδειξη μοναδικότητας.</p>',
             '<p>Τα μικρά residuals μόνα τους δεν αποδεικνύουν σωστές εστίες. Οι πίνακες εμφανίζουν χωριστά πραγματικά σφάλματα θέσης, χρόνου, ταχύτητας και βραδύτητας. Τα αποτελέσματα αφορούν το συγκεκριμένο seed/γεωμετρία και μία πραγματοποίηση θορύβου ανά επίπεδο.</p>',
             '<p><a href="comparison.csv">Συγκριτικός πίνακας CSV</a> · <a href="input_audit.json">Έλεγχος εισόδου</a> · <a href="configuration.yaml">Configuration</a> · <a href="synthetic_inputs.hd5">Όλα τα συνθετικά δεδομένα και το πλέγμα</a></p>', '</html>']
    (folder / 'report.html').write_text('\n'.join(body), encoding='utf-8')
