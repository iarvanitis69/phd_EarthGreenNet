"""Extend ONLY unresolved synthetic trial budgets, without changing application YAML.

No Optuna sampling, real observations, committed models or checkpoints are used.
Candidate parameters, prior active rays and numerical tolerances stay fixed.
Results at larger caps are combined with already terminal reference outcomes;
those trials terminate before the old cap and need not be run again.
"""
from __future__ import annotations

if __package__ in (None,''):
    import sys
    from pathlib import Path
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

import argparse
from copy import deepcopy
import hashlib
import html
import json
import logging
from pathlib import Path
import time
import numpy as np
import yaml
from incremental_eikonal_inversion.compare_averaging import REFERENCE,MODES,mode_config,contexts,decode,clone_active,errors
from incremental_eikonal_inversion.settings import load_config,DEFAULT_CONFIG
from incremental_eikonal_inversion.state import ModelState
from incremental_eikonal_inversion.eikonal import Eikonal
from incremental_eikonal_inversion.engine import candidate,GeometryNotSettled
from incremental_eikonal_inversion.storage import create_run
from incremental_eikonal_inversion.verification import code_id

PARENT_RUN=Path(__file__).with_name('outputs')/'2026_12_06_01_12_36_AVERAGING'
DEFAULT_LIMITS=(12,24,50,100)


def trial_key(row):
    return row['control'],row['context'],row['trial'],row['mode']


def budget_config(config,mode,limit):
    """Change one setting in a fresh synthetic configuration; never change bounds."""
    c=mode_config(config,mode)
    c['processing']['max_geometry_passes']=limit
    c['config_id']=hashlib.sha256(json.dumps({k:v for k,v in c.items() if k!='config_id'},sort_keys=True).encode()).hexdigest()
    return c


def pending_cases(rows):
    """Use recorded budget exhaustion, not a heuristic about step amplitudes."""
    return {(r['control'],r['context'],r['trial']) for r in rows
            if r['convergence_state']=='iteration_budget_exhausted'}


def trend(trace):
    """Quantitative diagnostics only; never replace the solver's acceptance rule."""
    values=np.asarray([r['max_abs_delta_a'] for r in trace],dtype=float)
    norms=np.asarray([r['l2_delta_a'] for r in trace],dtype=float)
    if not len(values):return {}
    ratios=np.divide(values[1:],values[:-1],out=np.full(max(0,len(values)-1),np.nan),where=values[:-1]>0)
    finite=ratios[-5:][np.isfinite(ratios[-5:])]
    return dict(first_max_abs_delta_a=float(values[0]),last_max_abs_delta_a=float(values[-1]),
                first_l2_delta_a=float(norms[0]),last_l2_delta_a=float(norms[-1]),
                tail_median_step_ratio=float(np.median(finite)) if len(finite) else None,
                max_step_reduction_factor=float(values[0]/values[-1]) if values[-1]>0 else None)


def combined_summary(original,extensions,limits):
    """Keep proved early terminations; replace only old budget-limited outcomes."""
    output=[]
    for limit in limits:
        replacements={trial_key(r):r for r in extensions if r['limit']==limit}
        for control in ('same_active_rays','same_zero_model'):
            for mode in MODES:
                rows=[replacements.get(trial_key(r),r) for r in original if r['control']==control and r['mode']==mode]
                missing=[r for r in rows if r['convergence_state']=='iteration_budget_exhausted'
                         and trial_key(r) not in replacements]
                if missing:raise ValueError('Missing extension for an originally unresolved trial')
                accepted=[r for r in rows if r['accepted']]
                output.append(dict(limit=limit,control=control,mode=mode,trials=len(rows),
                    problematic_trials=len(rows)-len(accepted),problematic_percent=100*(len(rows)-len(accepted))/len(rows),
                    cycles=sum(r['convergence_state']=='cycle' for r in rows),
                    iteration_budget_exhausted=sum(r['convergence_state']=='iteration_budget_exhausted' for r in rows),
                    reused_already_terminal_trials=sum(trial_key(r) not in replacements for r in rows),
                    reconstructed_wall_s=sum(r['wall_s'] for r in rows),
                    wall_time_note='Sum of retained original terminal timings and newly measured unresolved timings; not a fresh 126-trial timing run.'))
    return output


def diagnose(config,parent_run,folder,limits=DEFAULT_LIMITS):
    """Independent paired extensions on the same recorded synthetic contexts."""
    if not limits or limits[0]!=12 or tuple(sorted(set(limits)))!=tuple(limits) or any(type(n) is not int or n<12 for n in limits):
        raise ValueError('Limits must start at 12 and be distinct increasing integers')
    parent_run=Path(parent_run);folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    original_path=parent_run/'fixed_replay/trial_records.json'
    original=json.loads(original_path.read_text())
    selected=pending_cases(original)
    reference=json.loads(REFERENCE.read_text())
    archived={ep['path']:{r['number']:r for r in ep['trials']} for ep in reference['episodes']}
    original_by_key={trial_key(r):r for r in original}
    results=[];baseline_checks=[];started=time.perf_counter()
    for case in contexts(config,reference):
        current=sorted(k for k in selected if k[1]==case['path'])
        if not current:continue
        event=case['event'];grid=case['base'].grid
        for control,context,number in current:
            record=archived[context][number];h,parameters=decode(event,record['params'])
            for mode in MODES:
                c0=budget_config(config,mode,limits[0])
                state=(clone_active(case['base'],c0) if control=='same_active_rays' else ModelState(grid,c0))
                initial=(state.version,state.a.tobytes(),state.A.tobytes(),state.W.tobytes(),state.N.tobytes(),tuple(state.rays))
                for limit in limits:
                    c=budget_config(config,mode,limit);solver=Eikonal(grid,c['solver'])
                    logging.info('Budget extension control=%s context=%s trial=%d mode=%s cap=%d',control,context,number,mode,limit)
                    start=time.perf_counter()
                    row=dict(control=control,context=context,trial=number,mode=mode,limit=limit,event_id=event.id,
                             parameters=record['params'],config_id=c['config_id'])
                    try:
                        result=candidate(state,event,h,parameters,case['by_id'],solver,c)
                        row.update(accepted=True,convergence_state='converged',geometry_passes=result.geometry_passes,
                            cycle_length=0,mse_s2=result.losses[event.id],rmse_s=float(np.sqrt(result.losses[event.id])),
                            score=result.score,inner_trace=result.inner_trace,numerical_residuals=result.numerical_residuals,
                            **errors(result,case['truth_a'],case['true_h']))
                    except GeometryNotSettled as exc:row.update(accepted=False,**exc.diagnostics)
                    row['wall_s']=time.perf_counter()-start;row['trend']=trend(row['inner_trace'])
                    row['solver_stats']=dict(solver.stats)
                    assert initial==(state.version,state.a.tobytes(),state.A.tobytes(),state.W.tobytes(),state.N.tobytes(),tuple(state.rays)), 'Trial modified shared state'
                    if limit==12:
                        old=original_by_key[trial_key(row)]
                        baseline_checks.append(dict(key=list(trial_key(row)),classification_matches=row['convergence_state']==old['convergence_state'],
                            iterations_match=row['geometry_passes']==old['geometry_passes'],
                            score_error=float(abs(row['score']-old['score']))))
                    results.append(row)
                    (folder/'trial_extensions.json').write_text(json.dumps(results,indent=2))
                state.validate()
    summary=combined_summary(original,results,limits)
    report=dict(parent_run=str(parent_run.resolve()),reference_records_sha256=hashlib.sha256(original_path.read_bytes()).hexdigest(),
        code_id=code_id(),config_id=config['config_id'],limits=list(limits),
        unresolved_reference_cases=len(selected),new_trial_evaluations=len(results),
        baseline_checks=baseline_checks,baseline_reproduced=all(c['classification_matches'] and c['iterations_match'] and c['score_error']<1e-12 for c in baseline_checks),
        summary=summary,extensions=[{k:v for k,v in r.items() if k!='inner_trace'} for r in results],
        wall_s=time.perf_counter()-started,real_data_executed=False,application_configuration_modified=False,
        methodology='Only the diagnostic cap changes: same candidate parameters, active ray records, slowness bounds, solver, ray tracing and tolerances. No trial is committed.')
    (folder/'convergence_report.json').write_text(json.dumps(report,indent=2))
    (folder/'configuration.yaml').write_text(yaml.safe_dump(config,sort_keys=False,allow_unicode=True))
    plots(results,folder)
    write_html(report,folder/'convergence_report.html')
    return report


def plots(results,folder):
    import os
    os.environ.setdefault('MPLCONFIGDIR','/tmp/incremental-eikonal-matplotlib')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    cases=sorted({(r['control'],r['context'],r['trial']) for r in results})
    maximum=max(r['limit'] for r in results)
    fig,axes=plt.subplots(len(cases),2,figsize=(12,3*len(cases)),squeeze=False)
    for index,key in enumerate(cases):
        for mode,color in zip(MODES,('#737373','#2375ad')):
            r=next(r for r in results if (r['control'],r['context'],r['trial'])==key and r['mode']==mode and r['limit']==maximum)
            trace=r['inner_trace'];x=[v['iteration'] for v in trace]
            for ax,metric in zip(axes[index],('max_abs_delta_a','l2_delta_a')):
                ax.plot(x,[v[metric] for v in trace],label=f"{mode}: {r['convergence_state']} at {r['geometry_passes']}",color=color)
                ax.set_yscale('symlog',linthresh=1e-12);ax.set_xlabel('Internal pass');ax.set_ylabel(metric)
                ax.set_title(f'{key[0]} / {key[1]} / trial {key[2]}',fontsize=9);ax.grid(alpha=.2);ax.legend(fontsize=7)
    fig.tight_layout();fig.savefig(Path(folder)/'convergence_traces.png',dpi=140);plt.close(fig)


def write_html(report,path):
    def table(headers,rows):
        return '<table><tr>'+''.join('<th>'+html.escape(str(x))+'</th>' for x in headers)+'</tr>'+''.join('<tr>'+''.join('<td>'+html.escape(str(x))+'</td>' for x in row)+'</tr>' for row in rows)+'</table>'
    rows=[]
    for r in report['summary']:
        rows.append([r['limit'],r['control'],r['mode'],f"{r['problematic_trials']}/126 ({r['problematic_percent']:.2f}%)",r['cycles'],r['iteration_budget_exhausted']])
    body=['<!doctype html><html lang="el"><meta charset="utf-8"><title>Έλεγχος εσωτερικής σύγκλισης</title>',
        '<style>body{font:16px/1.5 system-ui;max-width:1300px;margin:32px auto;padding:0 20px}table{border-collapse:collapse;width:100%;margin:24px 0;font-size:14px}td,th{border:1px solid #ccd5de;padding:8px}th{background:#edf4f8}img{max-width:100%}.note{background:#fff3dc;padding:15px}</style>',
        '<h1>Περισσότερες εσωτερικές επαναλήψεις: αργή σύγκλιση ή ταλάντωση;</h1>',
        '<p>Μόνο ανεξάρτητοι συνθετικοί έλεγχοι. Δεν τροποποιήθηκε το configuration της εφαρμογής και δεν εκτελέστηκε πραγματική αντιστροφή.</p>',
        f"<p>Επεκτάθηκαν {report['unresolved_reference_cases']} περιπτώσεις από τους δύο αρχικούς ελέγχους, με τους ίδιους υποψήφιους συνδυασμούς. Έγιναν {report['new_trial_evaluations']} αξιολογήσεις. Αναπαραγωγή αρχικού cap=12: {report['baseline_reproduced']}. Συνολικός χρόνος: {report['wall_s']:.2f} s.</p>",
        '<p class="note">Οι ήδη συγκλίνουσες ή επιβεβαιωμένα κυκλικές δοκιμές τερματίζουν πριν από το αρχικό όριο και διατηρούνται. Ο παρακάτω πίνακας συνδυάζει αυτές τις τελικές καταστάσεις με τις νέες αξιολογήσεις των εκκρεμών δοκιμών· δεν είναι νέα Optuna αναζήτηση.</p>',
        table(['Όριο','Αρχική κατάσταση','Μέσος','Μη αποδεκτά','Επιβεβαιωμένοι κύκλοι','Εξαντλήσεις ορίου'],rows)]
    maximum=max(report['limits']);rows=[]
    for r in report['extensions']:
        if r['limit']!=maximum or r['mode']!='path_length_weighted':continue
        rows.append([r['control'],r['context'],r['trial'],r['convergence_state'],r['geometry_passes'],r['cycle_length'],
                     r['trend']['last_max_abs_delta_a'],r['trend']['last_l2_delta_a'],r['mse_s2'],r.get('slowness_relative_error')])
    body.extend([table(['Έλεγχος','Επεισόδιο','Trial','Κατάσταση','Περάσματα','Μήκος κύκλου','Τελικό max|Δa|','Τελικό L2','MSE s²','Σχετικό σφάλμα S'],rows),
                 '<img src="convergence_traces.png" alt="Μεταβολές a ανά εσωτερική επανάληψη">',
                 '<p><a href="convergence_report.json">Αριθμητική αναφορά</a> · <a href="trial_extensions.json">Πλήρεις ιστορίες</a></p></html>'])
    Path(path).write_text('\n'.join(body),encoding='utf-8')


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,default=DEFAULT_CONFIG)
    parser.add_argument('--reference-run',type=Path,default=PARENT_RUN)
    parser.add_argument('--output',type=Path)
    parser.add_argument('--limits',type=int,nargs='+',default=list(DEFAULT_LIMITS))
    args=parser.parse_args(argv);before=args.config.read_bytes();config=load_config(args.config)
    folder=args.output or create_run(config,prefix='CONVERGENCE')
    folder.mkdir(parents=True,exist_ok=True)
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(levelname)s %(message)s',force=True)
    logging.getLogger().addHandler(logging.FileHandler(folder/'diagnosis.log'))
    report=diagnose(config,args.reference_run,folder,tuple(args.limits))
    if before!=args.config.read_bytes():raise RuntimeError('Application configuration changed during diagnosis')
    logging.info('Convergence diagnosis complete: %s',folder/'convergence_report.html')
    return 0 if report['baseline_reproduced'] else 2


if __name__=='__main__':raise SystemExit(main())
