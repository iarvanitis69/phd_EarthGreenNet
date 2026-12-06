"""Synthetic-only smoothing comparison with immutable archived candidates.

The primary control starts every candidate at the same empty, zero model for
every lambda. The original sequential arithmetic contexts are replayed once as
a separate historical audit. Candidate scalars, sources and times are unaltered.
"""
from __future__ import annotations

if __package__ in (None, ''):
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
from copy import deepcopy
from dataclasses import replace
import hashlib
import html
import json
import logging
from pathlib import Path
import time
import unittest
import numpy as np
import optuna
import yaml
from scipy.special import expit
from incremental_eikonal_inversion.compare_averaging import REFERENCE, contexts, decode, clone_active, errors
from incremental_eikonal_inversion.data import Hypothesis
from incremental_eikonal_inversion.diagnostics import distribution, aggregate
from incremental_eikonal_inversion.eikonal import Eikonal
from incremental_eikonal_inversion.engine import candidate, GeometryNotSettled
from incremental_eikonal_inversion.evaluation import metrics
from incremental_eikonal_inversion.search import search
from incremental_eikonal_inversion.settings import load_config, DEFAULT_CONFIG
from incremental_eikonal_inversion.state import ModelState
from incremental_eikonal_inversion.storage import create_run, save
from incremental_eikonal_inversion.tests.helpers import problem
from incremental_eikonal_inversion.verification import synthetic_config, recovery, code_id, experiment_five

LAMBDAS = (0., .1, .25, .5, 1., 2.)
PROFILES = ('smooth', 'sharp')


def smoothing_config(config: dict, strength: float) -> dict:
    """Only lambda differs in the paired synthetic configurations (plus ID)."""
    c = synthetic_config(config)
    c['verification'] = deepcopy(config['verification'])
    c['voxel_averaging']['mode'] = 'arithmetic'
    c['spatial_smoothing'].update(enabled=True, **{'lambda': float(strength)})
    # Historical synthetic bounds, identical for ALL lambdas. The production
    # configuration keeps its own original [-10,10] bounds.
    c['search']['ray_a_bounds'] = [-2., 2.]
    canonical = {k: v for k, v in c.items() if k != 'config_id'}
    c['config_id'] = hashlib.sha256(json.dumps(canonical, sort_keys=True).encode()).hexdigest()
    return c


def archived_candidates(reference: dict) -> dict:
    """Deep copy only: never divide, clip, re-sample or change any parameter."""
    episodes = deepcopy(reference['episodes'])
    count = sum(len(e['trials']) for e in episodes)
    if count != 126 or reference['trial_count'] != 126:
        raise ValueError(f'Expected the historical 126 trials, found {count}')
    values = [v for e in episodes for t in e['trials'] for k, v in t['params'].items() if k.startswith('a_')]
    if not values or not np.isfinite(values).all() or min(values) < -2 or max(values) > 2:
        raise ValueError('Historical scalars do not fit their original synthetic limits')
    return dict(episodes=episodes, trial_count=count, parameter_transform='none',
                ray_a_bounds=[-2., 2.], min_ray_a=min(values), max_ray_a=max(values),
                trials_with_a_outside_unit_interval=sum(
                    any(abs(v) > 1 for k, v in t['params'].items() if k.startswith('a_'))
                    for e in episodes for t in e['trials']))


def state_id(state: ModelState) -> str:
    """Detect leaked provisional contributions, smoothed history or origins."""
    digest = hashlib.sha256()
    for key in ('a', 'a_data', 'a_neighbors', 'A', 'W', 'N', 'ever_traversed', 'cell_version'):
        digest.update(getattr(state, key).tobytes())
    digest.update(str(state.version).encode())
    digest.update(repr(sorted((rid, r.contribution, sorted(r.lengths.items())) for rid, r in state.rays.items())).encode())
    digest.update(repr(sorted((k, v.xyz.tolist(), v.t0) for k, v in state.hypotheses.items())).encode())
    return digest.hexdigest()


def evaluate_trial(state, event, h, parameters, by_id, solver, config, truth_a, true_h):
    """Record rejected finite MSE too, but never select it for model updates."""
    start = time.perf_counter()
    result = None
    try:
        result = candidate(state, event, h, parameters, by_id, solver, config)
        row = dict(accepted=True, mse_s2=result.losses[event.id], rmse_s=np.sqrt(result.losses[event.id]),
                   score=result.score, geometry_passes=result.geometry_passes,
                   convergence_state='converged', cycle_length=0, inner_trace=result.inner_trace,
                   changed_slowness_voxels=result.transaction.changed_cells().tolist(),
                   **errors(result, truth_a, true_h))
    except GeometryNotSettled as exc:
        row = dict(accepted=False, **exc.diagnostics)
    row.update(wall_s=time.perf_counter()-start,
               max_abs_delta_a=max((r['max_abs_delta_a'] for r in row['inner_trace']), default=0.),
               max_l2_delta_a=max((r['l2_delta_a'] for r in row['inner_trace']), default=0.))
    return row, result


def summarize(rows, episodes):
    accepted = [r for r in rows if r['accepted']]
    ids = {e['event_id'] for e in episodes}
    successes = {e['event_id'] for e in episodes if e['acceptable_solution']}
    affected={}
    for row in rows:
        # The frozen archive uses two distinct grids; equal flat IDs in them
        # are different voxels and cannot be collapsed into one union.
        grid_id='6x6x4' if row['context'].startswith(('experiment_1/','experiment_2/')) else '5x5x4'
        affected.setdefault(grid_id,set()).update(row.get('changed_slowness_voxels',[]))
    return dict(trials=len(rows), problematic_trials=len(rows)-len(accepted),
                problematic_percent=100*(len(rows)-len(accepted))/len(rows),
                cycles=sum(r['convergence_state']=='cycle' for r in rows),
                iteration_budget_exhausted=sum(r['convergence_state']=='iteration_budget_exhausted' for r in rows),
                accepted_events=len(successes), unique_events=len(ids),
                accepted_event_percent=100*len(successes)/len(ids),
                accepted_contexts=sum(e['acceptable_solution'] for e in episodes), contexts=len(episodes),
                internal_iterations=distribution([r['geometry_passes'] for r in rows]),
                max_abs_delta_a=max(r['max_abs_delta_a'] for r in rows),
                max_l2_delta_a=max(r['max_l2_delta_a'] for r in rows),
                accepted_mse_s2=distribution([r['mse_s2'] for r in accepted]),
                accepted_rmse_s=distribution([r['rmse_s'] for r in accepted]),
                selected_slowness_error=distribution([e['slowness_relative_error'] for e in episodes if e['acceptable_solution']]),
                selected_hypocenter_error_km=distribution([e['hypocenter_error_km'] for e in episodes if e['acceptable_solution']]),
                selected_origin_time_error_s=distribution([e['origin_time_error_s'] for e in episodes if e['acceptable_solution']]),
                affected_voxels=sum(len(ids) for ids in affected.values()),
                affected_voxels_by_grid={key:sorted(ids) for key,ids in affected.items()},
                wall_s=sum(r['wall_s'] for r in rows))


def replay(config: dict, folder: Path, reference: dict) -> dict:
    """Six fresh-zero controls, and a separate faithful historical audit."""
    folder.mkdir(parents=True, exist_ok=True)
    archived = archived_candidates(reference)
    (folder/'immutable_candidates.json').write_text(json.dumps(archived, indent=2))
    configs = {strength: smoothing_config(config, strength) for strength in LAMBDAS}
    for strength, c in configs.items():
        (folder/f'lambda_{strength:g}.yaml').write_text(yaml.safe_dump(c, sort_keys=False))
    trials = {ep['path']: ep['trials'] for ep in archived['episodes']}
    rows = []; episodes = []; audits = []
    for case in contexts(config, reference):
        event = case['event']; grid = case['base'].grid
        logging.info('Frozen smoothing replay: %s', case['path'])
        for strength, c in configs.items():
            state = ModelState(grid, c)
            if np.any(state.a) or state.rays or np.any(state.ever_traversed):
                raise AssertionError('The common starting model must be exactly zero and empty')
            identity = state_id(state); solver = Eikonal(grid, c['solver']); best = None
            for record in trials[case['path']]:
                h, parameters = decode(event, record['params'])
                row, result = evaluate_trial(state, event, h, parameters, case['by_id'], solver, c,
                                             case['truth_a'], case['true_h'])
                row.update(context=case['path'], event_id=event.id, trial=record['number'],
                           strength=strength, parameters=deepcopy(record['params']))
                rows.append(row)
                if result is not None and (best is None or result.score < best.score):
                    best = result
                if state_id(state) != identity:
                    raise AssertionError('Provisional trial modified its base model')
            selected = dict(context=case['path'], event_id=event.id, strength=strength,
                            acceptable_solution=best is not None)
            if best is not None:
                selected.update(mse_s2=best.losses[event.id], rmse_s=np.sqrt(best.losses[event.id]),
                                **errors(best, case['truth_a'], case['true_h']))
            episodes.append(selected); state.validate()
        # Original active rays and original candidates: check we reproduce the
        # old 42/126 result independently of the primary zero-start comparison.
        c = configs[0.]; state = clone_active(case['base'], c); solver = Eikonal(grid, c['solver'])
        for record in trials[case['path']]:
            h, parameters = decode(event, record['params'])
            row, _ = evaluate_trial(state, event, h, parameters, case['by_id'], solver, c,
                                    case['truth_a'], case['true_h'])
            audits.append(dict(context=case['path'], trial=record['number'], accepted=row['accepted'],
                               classification_matches=row['accepted']==(record['state']=='COMPLETE'),
                               score_difference=abs(row['score']-record['value'])
                               if row['accepted'] and record['value'] is not None else None))
        (folder/'trial_records.json').write_text(json.dumps(rows, indent=2))
    summary = [dict(strength=s, **summarize([r for r in rows if r['strength']==s],
                                           [e for e in episodes if e['strength']==s])) for s in LAMBDAS]
    report = dict(summary=summary, episode_best=episodes, candidate_manifest=archived,
                  initial_state='same zero a/a_data/N/A/W; no active rays or traversal history in every trial',
                  parameter_transform='none', historical_audit=audits,
                  historical_problematic_trials=sum(not a['accepted'] for a in audits),
                  historical_classifications_reproduced=all(a['classification_matches'] for a in audits),
                  max_historical_score_difference=max((a['score_difference'] for a in audits if a['score_difference'] is not None), default=0.))
    (folder/'summary.json').write_text(json.dumps(report, indent=2))
    return report


def select_strengths(summary):
    """Predeclared ranking: physical S recovery, then stability and runtime.

    Mean recovery of the best common-objective candidate per context is used.
    No missing contexts are allowed to look artificially good. This screening
    is followed by independent full searches on both smooth and sharp truths.
    """
    eligible = [r for r in summary if r['strength'] > 0 and r['accepted_contexts']==r['contexts']]
    ranked = sorted(eligible, key=lambda r: (r['selected_slowness_error']['mean'],
                                            r['problematic_trials'], r['wall_s']))
    return [0.] + [r['strength'] for r in ranked[:2]]


def common_accepted(rows: list[dict]) -> dict:
    """Avoid comparing loss distributions over different accepted populations."""
    strengths=sorted({r['strength'] for r in rows})
    maps={s:{(r['context'],r['trial']):r for r in rows if r['strength']==s and r['accepted']}
          for s in strengths}
    common=set.intersection(*(set(value) for value in maps.values()))
    return dict(count=len(common), keys=[list(k) for k in sorted(common)],
                note='Identical candidates accepted at every lambda; all other trials excluded from this paired loss comparison.',
                summary=[dict(strength=s, mse_s2=distribution([maps[s][k]['mse_s2'] for k in common]),
                              slowness_relative_error=distribution([maps[s][k]['slowness_relative_error'] for k in common]))
                         for s in strengths])


def truth_problem(config: dict, profile: str):
    """Same sources, receivers and truth across lambdas; only geology differs."""
    _, grid, first = problem((5, 5, 4))
    if profile == 'smooth':
        truth_a = -.7*np.exp(-np.sum((grid.centers-np.array([1.5, 1.8, 1.]))**2, axis=-1))
    elif profile == 'sharp':
        truth_a = np.where(grid.centers[..., 0] < 1.8, -.7, .7)
    else:
        raise ValueError('Unknown synthetic geology')
    truth_s = grid.minimum+(grid.maximum-grid.minimum)*expit(truth_a)
    solver = Eikonal(grid, config['solver']); events = []; hypotheses = {}
    for i, source in enumerate((np.array([.22, .35, .32]), np.array([2.7, .32, .4]))):
        h = Hypothesis(source, .04*i)
        event = replace(first, id=f'multiple_{i}',
                        reference=Hypothesis(source+[.015, .01, .01], h.t0+.01))
        events.append(replace(event, observed=h.t0+solver.sample(solver.solve(truth_s, source), event.receivers)))
        hypotheses[event.id] = h
    return grid, truth_a, events, hypotheses


def model_measures(state, truth_a):
    report = recovery(state, truth_a)
    # Actual contrast across the known planar discontinuity; the smooth case
    # is also reported as a regional contrast, not called an interface.
    left = state.grid.centers[..., 0] < 1.8
    truth_s = state.grid.minimum+(state.grid.maximum-state.grid.minimum)*expit(truth_a)
    contrast = float(state.slowness[~left].mean()-state.slowness[left].mean())
    true_contrast = float(truth_s[~left].mean()-truth_s[left].mean())
    report.update(recovered_contrast_s_per_km=contrast, true_contrast_s_per_km=true_contrast,
                  contrast_absolute_error_s_per_km=abs(contrast-true_contrast))
    return report


def adaptive(config: dict, folder: Path, strengths: list[float]) -> dict:
    """Full synthetic searches with equal seeds, budgets and source/a bounds."""
    results = []; pairs = []
    for profile in PROFILES:
        grid, truth_a, events, truth_h = truth_problem(config, profile)
        by_id = {e.id: e for e in events}
        for strength in strengths:
            c = smoothing_config(config, strength)
            for order, label in ((events, 'forward'), (events[::-1], 'reverse')):
                target = folder/profile/f'lambda_{strength:g}'/label
                target.mkdir(parents=True, exist_ok=True)
                (target/'configuration.yaml').write_text(yaml.safe_dump(c, sort_keys=False))
                logging.info('Adaptive smoothing: profile=%s lambda=%g order=%s', profile, strength, label)
                start = time.perf_counter(); state = ModelState(grid, c); solver = Eikonal(grid, c['solver'])
                history = []; rejected = []
                initial = metrics([e.reference.t0+solver.sample(solver.solve(state, e.reference.xyz), e.receivers)-e.observed for e in events])
                for j, event in enumerate(order):
                    before = state_id(state)
                    try:
                        best = search(state, event, by_id, solver, c, target/str(j))
                        if state_id(state) != before:
                            raise AssertionError('Search modified base before explicit commit')
                        best.transaction.commit(); state.validate()
                        history.append(dict(event=event.id, score=best.score, **model_measures(state, truth_a)))
                    except GeometryNotSettled as exc:
                        rejected.append(dict(event=event.id, reason=str(exc)))
                        if state_id(state) != before:
                            raise AssertionError('Rejected event modified global state')
                residuals = []; h_errors = []; t_errors = []
                for event in events:
                    h = state.hypotheses.get(event.id, event.reference)
                    residuals.append(h.t0+solver.sample(solver.solve(state, h.xyz), event.receivers)-event.observed)
                    h_errors.append(float(np.linalg.norm(h.xyz-truth_h[event.id].xyz)))
                    t_errors.append(float(abs(h.t0-truth_h[event.id].t0)))
                report = dict(profile=profile, strength=strength, order=label, event_order=[e.id for e in order],
                              initial=initial, final=metrics(residuals), recovery=model_measures(state, truth_a),
                              hypocenter_errors_km=h_errors, origin_time_errors_s=t_errors,
                              active_rays=len(state.rays), accepted_events=len(state.hypotheses), rejected_events=rejected,
                              history=history, wall_s=time.perf_counter()-start, solver_stats=solver.stats,
                              trials=aggregate(target), inverse_crime=True)
                save(target/'result.hd5', state, c, report, solver)
                with __import__('h5py').File(target/'result.hd5', 'a') as h:
                    h.create_dataset('truth_a', data=truth_a)
                (target/'report.json').write_text(json.dumps(report, indent=2))
                results.append(report)
                pairs.append((profile, strength, label, state.a.copy(), state.slowness.copy()))
    order_effect = []
    for profile in PROFILES:
        for strength in strengths:
            a, b = [p for p in pairs if p[0]==profile and p[1]==strength]
            order_effect.append(dict(profile=profile, strength=strength,
                                     max_abs_a_difference=float(np.max(abs(a[3]-b[3]))),
                                     slowness_relative_difference=float(np.linalg.norm(a[4]-b[4])/np.linalg.norm(a[4]))))
    result = dict(searches=results, order_effect=order_effect, selected_strengths=strengths,
                  seed=config['verification']['seed'], maximum_trials_per_event=config['verification']['synthetic_trials'],
                  selection_rule='smallest mean physical slowness error of context winners, then rejected trials, then time; up to two nonzero lambdas plus baseline')
    (folder/'summary.json').write_text(json.dumps(result, indent=2))
    return result


def figures(report: dict, folder: Path):
    """Standalone scientific plots, plus equal-scale 3-D model sections."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    rows = report['fixed_replay']['summary']; x = [r['strength'] for r in rows]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    axes[0].plot(x, [r['problematic_percent'] for r in rows], 'o-'); axes[0].set_ylabel('Rejected fixed trials (%)')
    axes[1].plot(x, [100*r['selected_slowness_error']['mean'] for r in rows], 'o-'); axes[1].set_ylabel('Mean selected S error (%)')
    axes[2].plot(x, [r['wall_s'] for r in rows], 'o-'); axes[2].set_ylabel('Wall time (s)')
    for ax in axes: ax.set_xlabel('Smoothing lambda'); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(folder/'fixed_smoothing.png', dpi=160); plt.close(fig)
    searches = report.get('adaptive_optuna', {}).get('searches', [])
    if not searches: return
    import h5py
    for profile in PROFILES:
        for order in ('forward', 'reverse'):
            items = [r for r in searches if r['profile']==profile and r['order']==order]
            fig, axes = plt.subplots(len(items)+1, 3, figsize=(10, 3*(len(items)+1)), squeeze=False)
            arrays = []
            for r in items:
                with h5py.File(folder/'adaptive'/profile/f"lambda_{r['strength']:g}"/order/'result.hd5') as h:
                    arrays.append(h['model/slowness'][:]); truth_a = h['truth_a'][:]
                    truth = h['grid/minimum'][:]+(h['grid/maximum'][:]-h['grid/minimum'][:])*expit(truth_a)
                    origin=h['grid/origin'][:];spacing=h['grid/spacing'][:]
            low, high = min(a.min() for a in [truth]+arrays), max(a.max() for a in [truth]+arrays)
            axis_pairs=((0,1),(0,2),(1,2))
            for i, (label, a) in enumerate([('Truth', truth)]+[(f"lambda={r['strength']:g}", a) for r, a in zip(items, arrays)]):
                slices = (a[:, :, a.shape[2]//2], a[:, a.shape[1]//2, :], a[a.shape[0]//2, :, :])
                for j, section in enumerate(slices):
                    x,y=axis_pairs[j]
                    extent=(origin[x],origin[x]+spacing[x]*a.shape[x],origin[y],origin[y]+spacing[y]*a.shape[y])
                    artist=axes[i,j].imshow(section.T, origin='lower', extent=extent, vmin=low, vmax=high, cmap='viridis')
                    axes[i,j].set_xlabel(('X','Y','Z')[x]+' (km)');axes[i,j].set_ylabel(('X','Y','Z')[y]+' (km)')
                    axes[i, j].set_title(label+' '+('XY', 'XZ', 'YZ')[j])
            fig.tight_layout(rect=(0,0,.91,1))
            fig.colorbar(artist,cax=fig.add_axes([.93,.12,.02,.76]),label='Slowness S (s/km)')
            fig.savefig(folder/f'{profile}_{order}_sections.png', dpi=160); plt.close(fig)


def html_report(report: dict, path: Path):
    def table(headers, rows):
        return '<table><tr>'+''.join('<th>'+html.escape(str(x))+'</th>' for x in headers)+'</tr>'+''.join(
            '<tr>'+''.join('<td>'+html.escape(str(x))+'</td>' for x in row)+'</tr>' for row in rows)+'</table>'
    fixed = report['fixed_replay']
    body = ['<!doctype html><html lang="el"><meta charset="utf-8"><title>Χωρική εξομάλυνση a</title>',
            '<style>body{font:16px/1.5 system-ui;max-width:1300px;margin:32px auto;padding:0 20px}table{border-collapse:collapse;width:100%;margin:24px 0}th,td{border:1px solid #ccd4dd;padding:7px}th{background:#edf4f8}img{max-width:100%}</style>',
            '<h1>Συνθετική σύγκριση χωρικής εξομάλυνσης a</h1>',
            '<p>Αυτούσια ιστορικά 126 trials, χωρίς διαίρεση ή clipping. Ίδια μηδενική αρχική κατάσταση σε κάθε trial και κάθε λ, ίδια δεδομένα, 12 περάσματα, ίδιοι υποψήφιοι χωροχρόνοι, ίδιες ανοχές. Αρχικά συνθετικά όρια a: [−2,+2]. Καμία πραγματική αντιστροφή.</p>',
            f"<p>Ιστορικός ανεξάρτητος έλεγχος με τις παλιές ενεργές ακτίνες: {fixed['historical_problematic_trials']}/126 προβληματικά. Αναπαραγωγή χαρακτηρισμών: {fixed['historical_classifications_reproduced']}. Μέγιστη διαφορά score: {fixed['max_historical_score_difference']:.3g}.</p>",
            '<p>Η κύρια σύγκριση ξεκινά από κοινό μηδενικό μοντέλο. Η διαφορά της βάσης λ=0 από το ιστορικό 42/126 οφείλεται στην αρχική κατάσταση και δεν αποδίδεται στην εξομάλυνση.</p>']
    rows = []
    for r in fixed['summary']:
        rows.append([r['strength'], f"{r['problematic_trials']}/126 ({r['problematic_percent']:.2f}%)", r['cycles'],
                     r['iteration_budget_exhausted'], f"{r['accepted_events']}/{r['unique_events']}",
                     f"{r['internal_iterations']['mean']:.2f}", f"{r['wall_s']:.2f}",
                     f"{r['accepted_mse_s2']['median']:.6g}", f"{100*r['selected_slowness_error']['mean']:.3f}"])
    body.append(table(['λ', 'Προβληματικά', 'Κύκλοι', 'Όριο 12', 'Events με λύση', 'Μέσες επαναλήψεις', 's', 'Median MSE αποδεκτών s²', 'Μέσο σφάλμα S επιλεγμένων %'], rows))
    body.append('<p>Η στήλη MSE αποδεκτών αφορά διαφορετικούς πληθυσμούς όταν αλλάζει η αποδοχή. Ο παρακάτω συμπληρωματικός πίνακας χρησιμοποιεί αποκλειστικά τους ίδιους αποδεκτούς υποψηφίους για όλες τις λ.</p>')
    paired=report.get('common_accepted',{})
    rows=[]
    for r in paired.get('summary',[]):
        rows.append([r['strength'],paired['count'],r['mse_s2']['median'],r['mse_s2']['mean'],
                     100*r['slowness_relative_error']['mean']])
    body.append(table(['λ','Κοινά αποδεκτά trials','Median MSE s²','Mean MSE s²','Mean σφάλμα S %'],rows))
    rows=[]
    for r in fixed['summary']:
        rows.append([r['strength'],r['max_abs_delta_a'],r['max_l2_delta_a'],
                     r['selected_hypocenter_error_km']['mean'],r['selected_origin_time_error_s']['mean'],r['affected_voxels']])
    body.append(table(['λ','Μέγιστο |Δa|','Μέγιστη νόρμα L2 Δa','Μέσο σφάλμα H επιλεγμένων km','Μέσο σφάλμα t0 s','Επηρεαζόμενα voxels στα δύο πλέγματα'],rows))
    body.append('<img src="fixed_smoothing.png" alt="Σταθερότητα, ανάκτηση, χρόνος">')
    rows = []
    for r in report.get('adaptive_optuna', {}).get('searches', []):
        d = r['trials']; rows.append([r['profile'], r['order'], r['strength'],
            f"{d['geometry_rejected_trials']}/{d['attempted_trials']}", r['accepted_events'],
            f"{1000*r['final']['rmse_s']:.2f}", f"{100*r['recovery']['slowness_relative_error']:.3f}",
            ', '.join(f'{1000*x:.1f}' for x in r['hypocenter_errors_km']),
            ', '.join(f'{1000*x:.1f}' for x in r['origin_time_errors_s']), f"{r['wall_s']:.2f}"])
    body.append(table(['Μοντέλο', 'Σειρά', 'λ', 'Προβληματικά trials', 'Events/2', 'RMSE ms', 'Σφάλμα S %', 'Σφάλματα H m', 'Σφάλματα t0 ms', 's'], rows))
    body.append('<p>Η επιλογή λ για τις χωριστές αναζητήσεις βασίστηκε πρώτα στο σφάλμα φυσικής ανάκτησης S των ελεγχόμενων trials, μετά στη σταθερότητα και στον χρόνο. Το Optuna κρατά το ίδιο objective όλων των ενεργών events. Τα δεδομένα παράγονται με την ίδια διακριτοποίηση (inverse crime), με δύο events και δύο σταθμούς· μικρό residual δεν τεκμηριώνει μοναδική ανάκτηση.</p>')
    body.append('<p>Οι απότομες ασυνέχειες ελέγχονται χωριστά και δεν επιλέγεται λ μόνο από το MSE. Αρχεία checkpoints με a_data/a_neighbors/a/N και ιστορικό διελεύσεων αποθηκεύονται ανά πείραμα.</p>')
    rows=[]
    for r in report.get('adaptive_optuna',{}).get('order_effect',[]):
        rows.append([r['profile'],r['strength'],r['max_abs_a_difference'],100*r['slowness_relative_difference']])
    body.append(table(['Μοντέλο','λ','Max διαφορά a μεταξύ σειρών','Σχετική διαφορά S μεταξύ σειρών %'],rows))
    rows=[]
    for r in report.get('adaptive_optuna',{}).get('searches',[]):
        if r['profile']=='sharp':
            v=r['recovery'];rows.append([r['order'],r['strength'],v['true_contrast_s_per_km'],
                v['recovered_contrast_s_per_km'],v['contrast_absolute_error_s_per_km']])
    body.append(table(['Σειρά απότομου μοντέλου','λ','Αληθινή αντίθεση S s/km','Ανακτημένη αντίθεση S s/km','Απόλυτο σφάλμα αντίθεσης'],rows))
    body.append('<h2>Incremental έναντι πλήρους Eikonal</h2>')
    rows=[]
    for r in report.get('solver_comparison',{}).get('cases',[]):
        rows.append([r['case'],r['mode'],r['max_field_difference_s'],r['ray_hausdorff_km'],
                     r['recomputed_nodes'],r['nodes'],1000*r['incremental_wall_s'],
                     1000*r['full_wall_s'],r['incremental_speedup']])
    body.append(table(['Αλλαγή','Επίλυση','Διαφορά T s','Διαφορά γεωμετρίας km','Νέοι κόμβοι','Σύνολο κόμβων','Incremental ms','Full ms','Επιτάχυνση'],rows))
    body.append('<p>Διάμεσοι χρόνοι πέντε επαναλήψεων. Η μετακίνηση πηγής χρησιμοποιεί πλήρη επίλυση και δεν παρουσιάζεται ως αυξητική επιτάχυνση. Στο ομογενές fixture το μέγιστο σχετικό σφάλμα έναντι αναλυτικών χρόνων είναι '+
                f"{100*report.get('solver_comparison',{}).get('homogeneous',{}).get('max_relative_error',0):.2f}%"+
                '· η ταύτιση incremental/full πιστοποιεί την ίδια διακριτή λύση, δεν εξαλείφει το σφάλμα διακριτοποίησης.</p>')
    baseline=next(r for r in fixed['summary'] if r['strength']==0)
    stable=[r['strength'] for r in fixed['summary'] if r['strength']>0 and r['problematic_trials']<baseline['problematic_trials']]
    improved=[r['strength'] for r in fixed['summary'] if r['strength']>0 and
              r['selected_slowness_error']['mean']<baseline['selected_slowness_error']['mean']]
    body.append('<h2>Αποτίμηση</h2><p>Στα ελεγχόμενα trials, λιγότερα προβληματικά trials από τη βάση είχαν οι λ '+
                html.escape(str(stable))+'. Μικρότερο μέσο φυσικό σφάλμα S των επιλεγμένων μοντέλων είχαν οι λ '+
                html.escape(str(improved))+'. Η επίδραση στις χωριστές αναζητήσεις ελέγχεται ανά γεωλογία και σειρά events. '+
                'Η μικρότερη τιμή arrival loss από μόνη της δεν τεκμηριώνει φυσική ανάκτηση ή διατήρηση πραγματικών ασυνεχειών. '+
                'Τα μικρά συνθετικά πειράματα δεν ορίζουν καθολικά βέλτιστη λ. Δεν εκτελέστηκαν πραγματικά δεδομένα.</p>')
    for profile in PROFILES:
        for order in ('forward', 'reverse'):
            if report.get('adaptive_optuna'): body.append(f'<img src="{profile}_{order}_sections.png" alt="Τομές {profile} {order}">')
    body.append('<p><a href="report.json">Πλήρης αριθμητική αναφορά</a> · <a href="fixed/trial_records.json">Όλα τα trials και εσωτερικές μεταβολές</a></p></html>')
    path.write_text('\n'.join(body), encoding='utf-8')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=DEFAULT_CONFIG)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args(argv); config = load_config(args.config)
    folder = args.output or create_run(config, prefix='SMOOTHING')
    folder.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s',
                        handlers=[logging.FileHandler(folder/'comparison.log')], force=True)
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    start = time.perf_counter(); original = REFERENCE.read_bytes()
    report = dict(reference_sha256=hashlib.sha256(original).hexdigest(), code_id=code_id(),
                  real_inversion_executed=False, parameter_transform='none', output=str(folder))
    suite = unittest.defaultTestLoader.discover(str(Path(__file__).with_name('tests')),
                                                top_level_dir=str(Path(__file__).resolve().parents[1]))
    with (folder/'tests.txt').open('w') as stream:
        result = unittest.TextTestRunner(stream=stream, verbosity=2).run(suite)
    report.update(unit_tests=result.testsRun, unit_tests_passed=result.wasSuccessful())
    if not result.wasSuccessful(): raise RuntimeError('Unit checks failed; synthetic comparison blocked')
    print(str(folder), flush=True)
    report['fixed_replay'] = replay(config, folder/'fixed', json.loads(original))
    report['common_accepted'] = common_accepted(json.loads((folder/'fixed/trial_records.json').read_text()))
    if not report['fixed_replay']['historical_classifications_reproduced']:
        raise RuntimeError('Historical audit differs; comparison blocked')
    (folder/'report.json').write_text(json.dumps(report, indent=2))
    strengths = select_strengths(report['fixed_replay']['summary'])
    print('Selected synthetic lambdas:', strengths, flush=True)
    report['adaptive_optuna'] = adaptive(config, folder/'adaptive', strengths)
    benchmark = folder/'solver_comparison'; benchmark.mkdir()
    report['solver_comparison'] = experiment_five(smoothing_config(config, 0.), benchmark)
    if REFERENCE.read_bytes() != original: raise RuntimeError('Historical archive changed')
    report['reference_unchanged'] = True
    report['wall_s'] = time.perf_counter()-start
    (folder/'report.json').write_text(json.dumps(report, indent=2))
    figures(report, folder); html_report(report, folder/'report.html')
    print(json.dumps(dict(output=str(folder), reference_unchanged=True, wall_s=report['wall_s'])), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
