"""Replay the exact archived 126 trials, then separate adaptive Optuna searches.

Two controls are explicit: identical active ray records (the averaging formula
can then change initial a), and identical zero initial fields/no active rays.
Only the averaging mode differs between paired runs. No real data are fitted.
"""
from __future__ import annotations

if __package__ in (None,''):
    import sys
    from pathlib import Path
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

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
from scipy.special import expit
from incremental_eikonal_inversion.settings import load_config,DEFAULT_CONFIG
from incremental_eikonal_inversion.tests.helpers import problem
from incremental_eikonal_inversion.data import Hypothesis
from incremental_eikonal_inversion.state import ModelState
from incremental_eikonal_inversion.engine import candidate,GeometryNotSettled
from incremental_eikonal_inversion.eikonal import Eikonal
from incremental_eikonal_inversion.storage import create_run,save
from incremental_eikonal_inversion.verification import synthetic_config,experiment_one,experiment_two,experiment_four,code_id
from incremental_eikonal_inversion.diagnostics import aggregate,distribution

REFERENCE=Path(__file__).with_name('reports')/'reference_126_trials.json'
MODES=('arithmetic','path_length_weighted')


def mode_config(config,mode):
    c=synthetic_config(config);c['verification']=deepcopy(config['verification'])
    c['spatial_smoothing']['enabled']=False  # preserve this historical two-averaging protocol
    c['search']['ray_a_bounds']=[-2.,2.]
    c['voxel_averaging']['mode']=mode
    c['config_id']=hashlib.sha256(json.dumps({k:v for k,v in c.items() if k!='config_id'},sort_keys=True).encode()).hexdigest()
    return c


def decode(event,parameters):
    h=(Hypothesis(np.array([parameters[k] for k in ('X','Y','Z')]),parameters['t0'])
       if 'X' in parameters else event.reference.copied())
    return h,{sid:float(parameters[f'a_{i}']) for i,sid in enumerate(event.stations)}


def clone_active(source,config):
    state=ModelState(source.grid,config)
    state.ever_traversed=source.ever_traversed.copy()
    if source.rays:
        tx=state.transaction()
        for ray in source.rays.values():tx.replace_ray(ray)
        tx.hypotheses={eid:h.copied() for eid,h in source.hypotheses.items()};tx.commit()
    if not source.rays:
        from incremental_eikonal_inversion.smoothing import snapshot
        state.a_neighbors,state.a=snapshot(state.a_data,state.N,state.ever_traversed,state.grid.shape,state.smoothing)
    return state


def contexts(config,reference):
    """Regenerate the original synthetic observations and pre-event active records."""
    c=mode_config(config,'arithmetic')
    _,grid,event=problem();event=replace(event,id='one_event',stations=event.stations[:1],
        receivers=event.receivers[:1],observed=event.observed[:1],weights=np.ones(1))
    state=ModelState(grid,c);solver=Eikonal(grid,c['solver'])
    truth=candidate(state,event,event.reference,{'S1':-.6},{event.id:event},solver,c)
    event=replace(event,observed=solver.sample(truth.field,event.receivers))
    truth_a=truth.transaction.overlay_a(np.arange(grid.reference.size)).reshape(grid.shape)
    yield dict(path='experiment_1/search',base=state,event=event,by_id={event.id:event},truth_a=truth_a,true_h=event.reference)
    _,grid,event=problem();event=replace(event,id='two_ray_event')
    state=ModelState(grid,c);solver=Eikonal(grid,c['solver'])
    truth=candidate(state,event,event.reference,{'S1':-.1,'S2':-.1},{event.id:event},solver,c)
    event=replace(event,observed=solver.sample(truth.field,event.receivers))
    truth_a=truth.transaction.overlay_a(np.arange(grid.reference.size)).reshape(grid.shape)
    yield dict(path='experiment_2/search',base=state,event=event,by_id={event.id:event},truth_a=truth_a,true_h=event.reference)
    _,grid,first=problem((5,5,4));solver=Eikonal(grid,c['solver'])
    truth_a=-.7*np.exp(-np.sum((grid.centers-np.array([1.5,1.8,1.]))**2,axis=-1))
    truth_s=grid.minimum+(grid.maximum-grid.minimum)*expit(truth_a)
    events=[];truth_h={}
    for i,source in enumerate((np.array([.22,.35,.32]),np.array([2.7,.32,.4]))):
        h=Hypothesis(source,.04*i)
        event=replace(first,id=f'multiple_{i}',reference=Hypothesis(source+[.015,.01,.01],h.t0+.01))
        events.append(replace(event,observed=h.t0+solver.sample(solver.solve(truth_s,h.xyz),event.receivers)))
        truth_h[event.id]=h
    by_id={e.id:e for e in events}
    archived={ep['path']:ep['trials'] for ep in reference['episodes']}
    for label,order in (('forward',events),('reverse',events[::-1])):
        state=ModelState(grid,c)
        for index,event in enumerate(order):
            path=f'experiment_4/{label}/{index}'
            yield dict(path=path,base=state,event=event,by_id=by_id,truth_a=truth_a,true_h=truth_h[event.id])
            # Only the historical winning ARITHMETIC model defines the next
            # reference context; new weighted results never alter reference data.
            winner=min((t for t in archived[path] if t['state']=='COMPLETE'),key=lambda t:t['value'])
            h,parameters=decode(event,winner['params'])
            selected=candidate(state,event,h,parameters,by_id,solver,c)
            selected.transaction.commit()


def errors(result,truth_a,true_h):
    tx=result.transaction;g=tx.base.grid
    a=tx.overlay_a(np.arange(g.reference.size)).reshape(g.shape)
    slow=g.minimum+(g.maximum-g.minimum)*expit(a)
    truth_s=g.minimum+(g.maximum-g.minimum)*expit(truth_a)
    return dict(hypocenter_error_km=float(np.linalg.norm(result.hypothesis.xyz-true_h.xyz)),
        origin_time_error_s=float(abs(result.hypothesis.t0-true_h.t0)),
        a_relative_error=float(np.linalg.norm(a-truth_a)/max(np.linalg.norm(truth_a),1e-15)),
        slowness_relative_error=float(np.linalg.norm(slow-truth_s)/np.linalg.norm(truth_s)),
        velocity_relative_error=float(np.linalg.norm(1/slow-1/truth_s)/np.linalg.norm(1/truth_s)))


def replay(config,folder,reference):
    """Both controls replay all exact stored candidates, not freshly sampled ones."""
    folder.mkdir(parents=True,exist_ok=True)
    configs={mode:mode_config(config,mode) for mode in MODES}
    archived={ep['path']:ep['trials'] for ep in reference['episodes']}
    all_rows=[];episodes=[];differences=[];historical_checks=[]
    for case in contexts(config,reference):
        logging.info('Frozen replay context %s',case['path'])
        event=case['event'];base=case['base'];grid=base.grid
        for control in ('same_active_rays','same_zero_model'):
            states={mode:(clone_active(base,configs[mode]) if control=='same_active_rays' else ModelState(grid,configs[mode]))
                    for mode in MODES}
            initial_delta=states[MODES[1]].a-states[MODES[0]].a
            differences.append(dict(path=case['path'],control=control,
                changed_initial_voxels=int(np.count_nonzero(initial_delta)),max_initial_delta_a=float(abs(initial_delta).max()),
                max_initial_delta_slowness=float(abs(states[MODES[1]].slowness-states[MODES[0]].slowness).max()),
                trials=len(archived[case['path']]),initial_physical_models_identical=bool(not np.count_nonzero(initial_delta))))
            solvers={mode:Eikonal(grid,configs[mode]['solver']) for mode in MODES};best={mode:None for mode in MODES}
            for record in archived[case['path']]:
                h,parameters=decode(event,record['params'])
                for mode in MODES:
                    state=states[mode];start=time.perf_counter()
                    row=dict(context=case['path'],control=control,mode=mode,trial=record['number'],
                             event_id=event.id,parameters=record['params'])
                    try:
                        result=candidate(state,event,h,parameters,case['by_id'],solvers[mode],configs[mode])
                        row.update(accepted=True,mse_s2=result.losses[event.id],rmse_s=float(np.sqrt(result.losses[event.id])),
                                   score=result.score,geometry_passes=result.geometry_passes,convergence_state='converged',
                                   cycle_length=0,inner_trace=result.inner_trace,**errors(result,case['truth_a'],case['true_h']))
                        if best[mode] is None or result.score<best[mode].score:best[mode]=result
                    except GeometryNotSettled as exc:
                        row.update(accepted=False,**exc.diagnostics)
                    row['wall_s']=time.perf_counter()-start
                    row['max_abs_delta_a']=max((r['max_abs_delta_a'] for r in row['inner_trace']),default=0.)
                    row['l2_delta_a']=max((r['l2_delta_a'] for r in row['inner_trace']),default=0.)
                    if control=='same_active_rays' and mode=='arithmetic':
                        historical_checks.append(dict(context=case['path'],trial=record['number'],
                            classification_matches=row['accepted']==(record['state']=='COMPLETE'),
                            score_difference=abs(row['score']-record['value']) if record['value'] is not None and row['accepted'] else None))
                    all_rows.append(row)
            for mode in MODES:
                selected=best[mode]
                summary=dict(context=case['path'],control=control,mode=mode,event_id=event.id,
                             acceptable_solution=selected is not None)
                if selected is not None:
                    summary.update(mse_s2=selected.losses[event.id],rmse_s=float(np.sqrt(selected.losses[event.id])),
                                   **errors(selected,case['truth_a'],case['true_h']))
                episodes.append(summary)
                states[mode].validate()
        (folder/'trial_records.json').write_text(json.dumps(all_rows,indent=2))
    summary=[]
    for control in ('same_active_rays','same_zero_model'):
        for mode in MODES:
            rows=[r for r in all_rows if r['control']==control and r['mode']==mode]
            accepted=[r for r in rows if r['accepted']]
            event_rows=[r for r in episodes if r['control']==control and r['mode']==mode]
            ids={r['event_id'] for r in event_rows}
            successful={r['event_id'] for r in event_rows if r['acceptable_solution']}
            summary.append(dict(control=control,mode=mode,trials=len(rows),problematic_trials=len(rows)-len(accepted),
                problematic_percent=100*(len(rows)-len(accepted))/len(rows),
                cycles=sum(r['convergence_state']=='cycle' for r in rows),
                iteration_budget_exhausted=sum(r['convergence_state']=='iteration_budget_exhausted' for r in rows),
                accepted_events=len(successful),unique_events=len(ids),
                internal_iterations=distribution([r['geometry_passes'] for r in rows]),
                max_abs_delta_a=max(r['max_abs_delta_a'] for r in rows),
                max_l2_delta_a=max(r['l2_delta_a'] for r in rows),
                accepted_mse_s2=distribution([r['mse_s2'] for r in accepted]),
                wall_s=sum(r['wall_s'] for r in rows)))
    report=dict(summary=summary,episode_best=episodes,initial_state_differences=differences,
        reference_classifications_reproduced=all(r['classification_matches'] for r in historical_checks),
        max_reference_score_difference=max((r['score_difference'] for r in historical_checks if r['score_difference'] is not None),default=0.),
        reference_checks=historical_checks,
        initial_state_note='Same-active-rays shares geometry/contributions; formula can change means. Same-zero-model is physically identical in all 126 trials.')
    (folder/'replay_summary.json').write_text(json.dumps(report,indent=2))
    return report


def adaptive(config,folder):
    """Separate full stochastic synthetic searches; same data/seed/budget per mode."""
    results={}
    for mode in MODES:
        c=mode_config(config,mode);results[mode]={}
        for number,fn in ((1,experiment_one),(2,experiment_two),(4,experiment_four)):
            target=folder/mode/f'experiment_{number}';target.mkdir(parents=True,exist_ok=True)
            logging.info('Adaptive Optuna mode=%s experiment=%d',mode,number)
            start=time.perf_counter()
            try:result=fn(c,target)
            except Exception as exc:
                logging.exception('Adaptive synthetic experiment failed')
                result=dict(passed=False,error=f'{type(exc).__name__}: {exc}')
            result['wall_s']=time.perf_counter()-start
            result['trial_diagnostics']=aggregate(target)
            (target/'report.json').write_text(json.dumps(result,indent=2))
            results[mode][str(number)]=result
    return results


def html_report(report,path):
    def table(headers,rows):
        return '<table><tr>'+''.join('<th>'+html.escape(str(x))+'</th>' for x in headers)+'</tr>'+''.join(
            '<tr>'+''.join('<td>'+html.escape(str(x))+'</td>' for x in row)+'</tr>' for row in rows)+'</table>'
    body=['<!doctype html><html lang="el"><meta charset="utf-8"><title>Σύγκριση μέσων όρων ακτίνων</title>',
        '<style>body{font:16px/1.5 system-ui;max-width:1250px;margin:32px auto;padding:0 20px}table{border-collapse:collapse;width:100%;margin:24px 0}th,td{border:1px solid #ccd4dd;padding:8px}th{background:#edf4f8}.note{background:#fff3dc;padding:14px}img{max-width:100%}</style>',
        '<h1>Αριθμητικός και σταθμισμένος μέσος όρος a</h1>',
        '<p>Μόνο συνθετικά δεδομένα. Ίδια φυσική Eikonal, sigmoid, υποψήφιοι συνδυασμοί, seeds, αριθμητικές ανοχές και όριο 12 εσωτερικών επαναλήψεων ανά μέθοδο.</p>']
    rows=[]
    for s in report['fixed_replay']['summary']:
        rows.append([s['control'],s['mode'],f"{s['problematic_trials']}/{s['trials']} ({s['problematic_percent']:.2f}%)",
            s['cycles'],s['iteration_budget_exhausted'],f"{s['accepted_events']}/{s['unique_events']}",
            s['internal_iterations']['mean'],s['accepted_mse_s2']['min'],s['accepted_mse_s2']['median'],f"{s['wall_s']:.2f}"])
    body += [table(['Έλεγχος','Μέσος','Προβληματικά','Κύκλοι','Όριο iterations','Events με λύση','Μέσες iterations','Min MSE','Median MSE','s'],rows),
        '<p class="note">Στον έλεγχο ίδιων ενεργών ακτίνων, 24 trials έχουν αναγκαστική αρχική διαφορά σε 2 voxels επειδή αλλάζει ο ορισμός του μέσου. Στον έλεγχο κοινού μηδενικού μοντέλου και τα 126 trials έχουν ακριβώς ίδια αρχικά φυσικά πεδία.</p>']
    for mode,experiments in report.get('adaptive_optuna',{}).items():
        body.append('<h2>Χωριστές αναζητήσεις Optuna: '+mode+'</h2>')
        rows=[]
        for n,r in experiments.items():
            d=r['trial_diagnostics'];rows.append([n,d['attempted_trials'],d['geometry_rejected_percent'],
                d['event_count']-d['events_without_any_acceptable_solution'],r['wall_s'],r.get('final',{}).get('mse')])
        body.append(table(['Πείραμα','Trials','Προβληματικά %','Events με λύση','s','Τελικό MSE'],rows))
        if 'orders' in experiments.get('4',{}):
            rows=[]
            for r in experiments['4']['orders']:
                rows.append([' → '.join(r['order']),r['initial']['mse'],r['final']['mse'],r['final']['rmse_s'],
                    r['recovery']['slowness_relative_error'],r['hypocenter_errors_km'],r['origin_time_errors_s']])
            body.append(table(['Σειρά events','Αρχικό MSE','Τελικό MSE','RMSE s','Σχετικό σφάλμα S','Σφάλματα H km','Σφάλματα t0 s'],rows))
    body.append('<p>Αναλυτικές τιμές και όλες οι εσωτερικές μεταβολές: <a href="averaging_comparison.json">JSON αναφορά</a>. Η μείωση MSE δεν αποδεικνύει μοναδική ανάκτηση του 3-D μοντέλου.</p></html>')
    Path(path).write_text('\n'.join(body),encoding='utf-8')


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,default=DEFAULT_CONFIG)
    parser.add_argument('--output',type=Path)
    parser.add_argument('--skip-adaptive',action='store_true',help='Only fixed-parameter replay (diagnostic)')
    args=parser.parse_args(argv);config=load_config(args.config)
    folder=args.output or create_run(config,prefix='AVERAGING');folder.mkdir(parents=True,exist_ok=True)
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(levelname)s %(message)s',force=True)
    logging.getLogger().addHandler(logging.FileHandler(folder/'comparison.log'))
    start=time.perf_counter();reference=json.loads(REFERENCE.read_text())
    suite=unittest.defaultTestLoader.discover(str(Path(__file__).with_name('tests')),
                                             top_level_dir=str(Path(__file__).resolve().parents[1]))
    with (folder/'tests.txt').open('w') as stream:tests=unittest.TextTestRunner(stream=stream,verbosity=2).run(suite)
    if not tests.wasSuccessful():raise RuntimeError('Automated checks failed; comparison blocked')
    report=dict(config_id=config['config_id'],code_id=code_id(),unit_tests=tests.testsRun,
                reference_trials_sha256=hashlib.sha256(REFERENCE.read_bytes()).hexdigest(),real_data_executed=False)
    report['fixed_replay']=replay(config,folder/'fixed_replay',reference)
    if not args.skip_adaptive:report['adaptive_optuna']=adaptive(config,folder/'adaptive_optuna')
    report['wall_s']=time.perf_counter()-start
    (folder/'averaging_comparison.json').write_text(json.dumps(report,indent=2))
    html_report(report,folder/'averaging_comparison.html')
    logging.info('Comparison complete: %s',folder/'averaging_comparison.html')
    return 0


if __name__=='__main__':raise SystemExit(main())
