"""Read-only diagnosis of synthetic model deterioration, without new searches.

Replays archived COMPLETE candidates through the unchanged candidate function.
All trial transactions and commits belong to disposable in-memory states.
SQLite studies are opened mode=ro; source results/configuration stay untouched.
"""
from __future__ import annotations

if __package__ in (None, ''):
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent))

import argparse
import csv
import hashlib
import html
import json
import logging
from pathlib import Path
import sqlite3
import time

import h5py
import numpy as np
from scipy.special import expit
import yaml

from incremental_eikonal_inversion.compare_averaging import clone_active, decode
from incremental_eikonal_inversion.compare_smoothing import truth_problem, state_id
from incremental_eikonal_inversion.data import Hypothesis
from incremental_eikonal_inversion.eikonal import Eikonal
from incremental_eikonal_inversion.engine import candidate, GeometryNotSettled, affected_events
from incremental_eikonal_inversion.evaluation import metrics
from incremental_eikonal_inversion.rays import extract
from incremental_eikonal_inversion.search import bounds
from incremental_eikonal_inversion.state import ModelState
from incremental_eikonal_inversion.storage import create_run

ROOT = Path(__file__).resolve().parent
DEFAULT_SOURCE = ROOT/'incremental_eikonal_inversion/outputs/2026_12_06_01_50_21_SMOOTHING/adaptive/smooth/lambda_0/forward'


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def archived_trials(folder: Path) -> list[dict]:
    """Use native SQLite read-only access, avoiding Optuna storage migrations."""
    connection=sqlite3.connect(f'{(folder/"study.sqlite3").resolve().as_uri()}?mode=ro', uri=True)
    output=[]
    try:
        for tid,number,state in connection.execute('SELECT trial_id,number,state FROM trials ORDER BY number'):
            values=connection.execute('SELECT value FROM trial_values WHERE trial_id=?',(tid,)).fetchall()
            params=dict(connection.execute('SELECT param_name,param_value FROM trial_params WHERE trial_id=?',(tid,)))
            attrs={key:json.loads(value) for key,value in connection.execute(
                'SELECT key,value_json FROM trial_user_attributes WHERE trial_id=?',(tid,))}
            output.append(dict(number=number,state=state,value=values[0][0] if values else None,params=params,attrs=attrs))
    finally:
        connection.close()
    return output


def model_error(slow: np.ndarray, truth: np.ndarray, mask: np.ndarray) -> float:
    return float(100*np.linalg.norm((slow-truth)[mask])/np.linalg.norm(truth[mask]))


def arrivals(model, hypotheses, events, solver: Eikonal) -> dict:
    rows=[];residuals=[]
    for event in events:
        h=hypotheses[event.id]
        tau=solver.sample(solver.solve(model,h.xyz),event.receivers)
        residual=h.t0+tau-event.observed;residuals.append(residual)
        rows.append(dict(event_id=event.id,xyz=h.xyz.tolist(),t0=h.t0,
                         observed_s=event.observed.tolist(),travel_s=tau.tolist(),
                         residual_s=residual.tolist(),mse_s2=float(np.mean(residual**2)),
                         rmse_ms=float(1000*np.sqrt(np.mean(residual**2)))))
    return dict(metrics=metrics(residuals),events=rows)


def field_stats(state: ModelState, truth: np.ndarray, true_a: np.ndarray, mask: np.ndarray) -> dict:
    delta=state.slowness-state.grid.reference;true_delta=truth-state.grid.reference
    altered=mask&(np.abs(delta)>1e-12)
    return dict(common_ray_error_percent=model_error(state.slowness,truth,mask),
                global_error_percent=model_error(state.slowness,truth,np.ones(mask.shape,bool)),
                common_voxels=int(mask.sum()),active_voxels=int(np.count_nonzero(state.N)),
                altered_common_voxels=int(altered.sum()),
                wrong_sign_common_voxels=int(np.count_nonzero(altered&(delta*true_delta<0))),
                a_min=float(state.a.min()),a_max=float(state.a.max()),
                slowness_min=float(state.slowness.min()),slowness_max=float(state.slowness.max()),
                true_a_min=float(true_a.min()),true_a_max=float(true_a.max()))


def replay(events, truth_h, truth_a, truth, mask, grid, config, source: Path, folder: Path) -> tuple[dict,list[ModelState],list[list[dict]],list[dict]]:
    """Replay original selections and all completed scores; no Optuna sampling."""
    solver=Eikonal(grid,config['solver']);by_id={e.id:e for e in events}
    states=[ModelState(grid,config)];stages=[];all_rows=[];trials_by_event=[];selected=[]
    catalog={e.id:e.reference.copied() for e in events}

    def stage_record(state,label):
        h={e.id:state.hypotheses.get(e.id,e.reference).copied() for e in events}
        return dict(label=label,field=field_stats(state,truth,truth_a,mask),
                    selected_or_catalog_sources=arrivals(state,h,events,solver),
                    true_sources=arrivals(state,truth_h,events,solver),
                    hypotheses={eid:dict(xyz=v.xyz.tolist(),t0=v.t0,
                        position_error_m=1000*float(np.linalg.norm(v.xyz-truth_h[eid].xyz)),
                        origin_error_ms=1000*(v.t0-truth_h[eid].t0)) for eid,v in h.items()})

    stages.append(stage_record(states[0],'initial'))
    transitions=[]
    for index,event in enumerate(events):
        logging.info('Replay source event %d/2',index+1)
        base=states[-1];identity=state_id(base);records=archived_trials(source/str(index));trials_by_event.append(records)
        region=bounds(solver,event,config)
        if not all(region.contains(decode(event,r['params'])[0]) for r in records):
            raise RuntimeError('Archived candidate outside the original source search region')
        complete=[r for r in records if r['state']=='COMPLETE'];winner=min(complete,key=lambda r:r['value'])
        score_differences=[]
        for record in complete:
            h,parameters=decode(event,record['params'])
            result=candidate(base,event,h,parameters,by_id,solver,config)
            difference=abs(result.score-record['value']);score_differences.append(difference)
            np.testing.assert_allclose(result.score,record['value'],rtol=0,atol=1e-12)
            slow=result.transaction.slowness_values(np.arange(truth.size)).reshape(truth.shape)
            all_rows.append(dict(event_id=event.id,number=record['number'],score=result.score,
                event_mse=result.losses[event.id],losses=result.losses,
                common_ray_error_percent=model_error(slow,truth,mask),
                hypocenter_error_m=1000*float(np.linalg.norm(h.xyz-truth_h[event.id].xyz)),
                origin_error_ms=1000*(h.t0-truth_h[event.id].t0),parameters=record['params']))
            assert state_id(base)==identity
        new=clone_active(base,config)
        h,parameters=decode(event,winner['params'])
        before_h={e.id:base.hypotheses.get(e.id,e.reference).copied() for e in events}
        before=arrivals(base,before_h,events,solver)
        result=candidate(new,event,h,parameters,by_id,solver,config)
        changed=result.transaction.changed_cells(config['processing']['changed_slowness_tolerance'])
        previous_a=new.a.copy();previous_n=new.N.copy()
        result.transaction.commit();new.validate();states.append(new)
        stages.append(stage_record(new,f'after_event_{index}'))
        affected=affected_events(new,changed,solver,by_id,config)
        transitions.append(dict(event_id=event.id,winner_number=winner['number'],parameters=winner['params'],
            archived_attempts=len(records),complete=len(complete),rejected=len(records)-len(complete),
            max_score_replay_difference=max(score_differences),
            before_all_events=before['metrics'],after_all_events=stages[-1]['selected_or_catalog_sources']['metrics'],
            candidate_losses=result.losses,candidate_score=result.score,
            before_hypotheses_data_loss_sum=sum(r['mse_s2'] for r in before['events']),
            affected_events_after_commit=affected,
            common_cell_updates=[dict(voxel=int(c),old_a=float(previous_a.flat[c]),new_a=float(new.a.flat[c]),
                                     old_N=int(previous_n.flat[c]),new_N=int(new.N.flat[c]))
                                 for c in np.flatnonzero((previous_n>0)&(new.N!=previous_n))]))
        selected.append(winner)
        with h5py.File(folder/f'replayed_stage_{index+1}.hd5','w') as archive:
            archive.create_dataset('a',data=new.a);archive.create_dataset('slowness',data=new.slowness)
            archive.create_dataset('N',data=new.N);archive.create_dataset('truth',data=truth)
            archive.create_dataset('common_ray_mask',data=mask)
    with h5py.File(source/'result.hd5','r') as archive:
        np.testing.assert_allclose(states[-1].a,archive['model/a'][:],rtol=0,atol=1e-14)
        np.testing.assert_allclose(states[-1].slowness,archive['model/slowness'][:],rtol=0,atol=1e-15)
    summary=dict(stages=stages,transitions=transitions,archived_completed_trials=all_rows,
                 final_checkpoint_reproduced=True,score_replay_max_difference=max(t['max_score_replay_difference'] for t in transitions))
    return summary,states,trials_by_event,selected


def decomposition(state,truth,events,truth_h,solver: Eikonal) -> list[dict]:
    """Exact residual split: origin + source location + slowness contribution."""
    rows=[]
    for event in events:
        true_h=truth_h[event.id];h=state.hypotheses[event.id]
        true_tau=solver.sample(solver.solve(truth,true_h.xyz),event.receivers)
        moved_tau=solver.sample(solver.solve(truth,h.xyz),event.receivers)
        estimated_tau=solver.sample(solver.solve(state,h.xyz),event.receivers)
        for j,sid in enumerate(event.stations):
            origin=h.t0-true_h.t0;source=moved_tau[j]-true_tau[j];model=estimated_tau[j]-moved_tau[j]
            residual=h.t0+estimated_tau[j]-event.observed[j]
            np.testing.assert_allclose(origin+source+model,residual,rtol=0,atol=1e-14)
            rows.append(dict(event_id=event.id,station_id=sid,origin_ms=float(1000*origin),
                             source_ms=float(1000*source),slowness_ms=float(1000*model),residual_ms=float(1000*residual)))
    return rows


def controls(states,truth,truth_a,events,truth_h,mask,config) -> dict:
    grid=states[0].grid;solver=Eikonal(grid,config['solver'])
    catalog={e.id:e.reference.copied() for e in events}
    selected={e.id:states[-1].hypotheses[e.id].copied() for e in events}
    factorial=[]
    for label,model in [('reference',grid.reference),('true',truth),('after_first',states[1].slowness),('final',states[-1].slowness)]:
        for source_label,hypotheses in [('true',truth_h),('catalog',catalog),('selected',selected)]:
            result=arrivals(model,hypotheses,events,solver)
            factorial.append(dict(model=label,hypotheses=source_label,**result))
    true_check=next(r for r in factorial if r['model']=='true' and r['hypotheses']=='true')
    assert true_check['metrics']['max_absolute_s']<1e-12
    # Analytic t0-only diagnostic for a FROZEN reference field and fixed xyz.
    # This is not a new search and does not change any original selected model.
    t0_controls=[]
    for label,source_h in [('catalog_xyz',catalog),('true_xyz',truth_h)]:
        h_opt={};inside=[]
        for event in events:
            tau=solver.sample(solver.solve(grid.reference,source_h[event.id].xyz),event.receivers)
            h=Hypothesis(source_h[event.id].xyz.copy(),float(np.mean(event.observed-tau)))
            h_opt[event.id]=h;inside.append(bounds(solver,event,config).contains(h))
        # Verify that this analytic diagnostic is also feasible under the
        # original ray-vote fixed-point equations, not just a forward-only fit.
        disposable=ModelState(grid,config);by_id={e.id:e for e in events}
        candidate_scores=[]
        for event in events:
            feasible=candidate(disposable,event,h_opt[event.id],{sid:0. for sid in event.stations},by_id,solver,config)
            candidate_scores.append(feasible.score)
            feasible.transaction.commit();disposable.validate()
        np.testing.assert_array_equal(disposable.slowness,grid.reference)
        verified=arrivals(disposable,h_opt,events,solver)
        t0_controls.append(dict(label=label,formula='t0 = mean(t_obs - tau) for frozen S_ref and fixed xyz',
            all_inside_original_bounds=all(inside),hypotheses={eid:dict(xyz=h.xyz.tolist(),t0=h.t0) for eid,h in h_opt.items()},
            arrivals=verified,original_candidate_fixed_point_verified=True,unchanged_reference_model_verified=True,
            sequential_candidate_scores=candidate_scores,
            common_ray_error_percent=model_error(grid.reference,truth,mask)))
    # Every current/true source is tested against full FMM, including the cell
    # to node interpolation used by the archived candidate transactions.
    numerical=[]
    for j,state in enumerate(states):
        for event in events:
            h=state.hypotheses.get(event.id,event.reference)
            inc=solver.solve(state,h.xyz);full=solver.solve(state,h.xyz,force_full=True)
            numerical.append(dict(stage=j,event_id=event.id,
                max_field_difference_s=float(np.max(abs(inc.times-full.times))),
                max_receiver_difference_s=float(np.max(abs(solver.sample(inc,event.receivers)-solver.sample(full,event.receivers))))))
    return dict(factorial=factorial,analytic_frozen_model_t0_controls=t0_controls,
                true_model_regenerates_observations=true_check['metrics'],full_vs_incremental=numerical,
                decomposition=decomposition(states[-1],truth,events,truth_h,solver))


def representability(grid,truth_a,truth,events,truth_h,mask,config) -> dict:
    """Oracle static projection, explicitly NOT an admissible Eikonal inversion.

    Shows the representational restriction of one scalar per ray on the known
    true geometry. It is not a lower bound for the nonlinear moving-ray model.
    """
    solver=Eikonal(grid,config['solver']);rays=[]
    for event in events:
        h=truth_h[event.id]
        rays.extend(extract(solver,solver.solve(truth,h.xyz),event,h,{sid:0. for sid in event.stations},config['rays']))
    incidence=np.zeros((truth.size,len(rays)))
    for j,ray in enumerate(rays):incidence[list(ray.lengths),j]=1.
    counts=incidence.sum(axis=1)
    matrix=np.divide(incidence,counts[:,None],out=np.zeros_like(incidence),where=counts[:,None]>0)
    selected=matrix[mask.ravel()];target=truth_a[mask]
    scalars,_,rank,_=np.linalg.lstsq(selected,target,rcond=None)
    projected=(matrix@scalars).reshape(truth.shape)
    slow=grid.minimum+(grid.maximum-grid.minimum)*expit(projected)
    return dict(rays=len(rays),observations=sum(len(e.stations) for e in events),
        unknown_source_parameters=4*len(events),unknown_ray_scalars=len(rays),voxel_count=truth.size,
        static_matrix_rank=int(rank),oracle_scalars=scalars.tolist(),
        relative_a_projection_error_percent=float(100*np.linalg.norm(selected@scalars-target)/np.linalg.norm(target)),
        projected_common_S_error_percent=model_error(slow,truth,mask),
        per_true_ray_a_ranges=[dict(event_id=r.event_id,station_id=r.station_id,voxels=len(r.lengths),
            min_true_a=float(truth_a.ravel()[list(r.lengths)].min()),max_true_a=float(truth_a.ravel()[list(r.lengths)].max())) for r in rays],
        interpretation='Diagnostic least-squares projection of known a_true at frozen true rays. Not an admissible candidate, not an Eikonal fixed point, not a bound for nonlinear S recovery.')


def jacobian_check(base,event,truth_h,record,by_id,config) -> dict:
    """Finite-difference sensitivity/rank diagnostic, never used for updates."""
    solver=Eikonal(base.grid,config['solver']);identity=state_id(base)
    keys=('X','Y','Z','t0','a_0','a_1');center=np.array([record['params'][k] for k in keys])
    steps=np.array([1e-5,1e-5,1e-5,1e-6,1e-4,1e-4]);matrices=[]
    def predicted(values):
        h=Hypothesis(values[:3],float(values[3]));params=dict(zip(event.stations,values[4:]))
        result=candidate(base,event,h,params,by_id,solver,config)
        return h.t0+solver.sample(result.field,event.receivers)
    try:
        for factor in (1.,.5):
            cols=[]
            for j,eps in enumerate(steps*factor):
                delta=np.zeros(len(keys));delta[j]=eps
                cols.append((predicted(center+delta)-predicted(center-delta))/(2*eps))
            matrices.append(np.array(cols).T)
    except GeometryNotSettled as exc:
        assert state_id(base)==identity
        return dict(evaluated=False,reason=str(exc),rows=len(event.stations),columns=len(keys))
    difference=float(np.linalg.norm(matrices[0]-matrices[1])/np.linalg.norm(matrices[1]))
    singular=np.linalg.svd(matrices[1],compute_uv=False)
    rank=int(np.count_nonzero(singular>singular.max()*1e-6))
    assert state_id(base)==identity
    return dict(evaluated=True,parameters=keys,units=['km','km','km','s','dimensionless','dimensionless'],
        derivative_steps=steps.tolist(),matrix=matrices[1].tolist(),step_halving_relative_difference=difference,
        singular_values=singular.tolist(),rank=rank,nullity=len(keys)-rank,
        interpretation='Local 2-arrival / 6-parameter data map; no sensitivities used for optimization.')


def report_html(report: dict, path: Path) -> None:
    def table(headers,rows):
        return '<table><tr>'+''.join('<th>'+html.escape(str(x))+'</th>' for x in headers)+'</tr>'+''.join(
            '<tr>'+''.join('<td>'+html.escape(str(x))+'</td>' for x in row)+'</tr>' for row in rows)+'</table>'
    body=['<!doctype html><html lang="el"><meta charset="utf-8"><title>Διάγνωση επιδείνωσης ανάκτησης S</title>',
          '<style>body{font:16px/1.5 system-ui;max-width:1250px;margin:32px auto;padding:0 20px}table{border-collapse:collapse;width:100%;margin:24px 0}th,td{border:1px solid #ccd4dd;padding:8px}th{background:#edf4f8}img{max-width:100%}</style>',
          '<h1>Γιατί το σφάλμα στην περιοχή των ακτίνων αυξήθηκε;</h1>',
          '<p>Μόνο αναπαραγωγή αποθηκευμένων συνθετικών trials με αμετάβλητο candidate/solver, χωρίς νέα αναζήτηση Optuna. Η ίδια μάσκα 25 voxels των αληθινών ακτίνων εφαρμόζεται σε όλα τα στάδια. Τα αρχικά αρχεία ανοίγονται μόνο για ανάγνωση.</p>']
    rows=[]
    for s in report['replay']['stages']:
        d=s['field'];a=s['selected_or_catalog_sources']['metrics']
        rows.append([s['label'],f"{d['common_ray_error_percent']:.4f}",f"{d['global_error_percent']:.4f}",
                     f"{a['rmse_ms']:.4f}",d['wrong_sign_common_voxels'],d['altered_common_voxels']])
    body.append(table(['Στάδιο','Σφάλμα S στην κοινή περιοχή %','Σφάλμα S όλου πλέγματος %','RMSE όλων των αφίξεων ms','Voxels με λάθος πρόσημο μεταβολής','Μεταβληθέντα voxels στη μάσκα'],rows))
    rows=[]
    for r in report['replay']['transitions']:
        rows.append([r['event_id'],r['winner_number'],r['archived_attempts'],r['complete'],r['parameters'],r['candidate_losses'],r['affected_events_after_commit']])
    body.append(table(['Event','Επιλεγμένο trial','Attempts','Αποδεκτά','Παράμετροι','Επιμέρους MSE s²','Events που θα απαιτούσαν έλεγχο ουράς'],rows))
    body.append('<p>Η κύρια επιδείνωση εμφανίζεται ήδη στην πρώτη ενημέρωση. Η δεύτερη ενημέρωση μειώνει μερικώς το σφάλμα. Το πρώτο objective αφορά μόνο τον πρώτο σεισμό, ενώ το τελικό RMSE υπολογίζεται και στους δύο.</p>')
    rows=[]
    for s in report['replay']['stages']:
        for eid,h in s['hypotheses'].items():
            rows.append([s['label'],eid,h['position_error_m'],h['origin_error_ms']])
    body.append(table(['Στάδιο','Event','Σφάλμα θέσης m','Υπογεγραμμένο σφάλμα t0 ms'],rows))
    body.append('<h2>Αποσύνθεση τελικών residuals</h2><p>Residual = σφάλμα t0 + επίδραση μετακίνησης πηγής στο S_true + επίδραση αλλαγής S στη θέση της εκτιμημένης πηγής. Πρόκειται για ακριβή διαφορά χρόνων, όχι γραμμική προσέγγιση.</p>')
    rows=[[r['event_id'],r['station_id'],*[f"{r[k]:.4f}" for k in ('origin_ms','source_ms','slowness_ms','residual_ms')]] for r in report['controls']['decomposition']]
    body.append(table(['Event','Σταθμός','Δt0 ms','Επίδραση θέσης ms','Επίδραση S ms','Residual ms'],rows))
    rows=[[r['model'],r['hypotheses'],f"{r['metrics']['rmse_ms']:.5f}"] for r in report['controls']['factorial']]
    body.append(table(['Πεδίο S','Χωροχρόνοι','RMSE όλων των αφίξεων ms'],rows))
    rows=[[r['label'],r['all_inside_original_bounds'],r['arrivals']['metrics']['rmse_ms'],r['common_ray_error_percent']] for r in report['controls']['analytic_frozen_model_t0_controls']]
    body.append('<p>Αναλυτικός διαγνωστικός έλεγχος: κρατάμε S_ref και xyz σταθερά και υπολογίζουμε μόνο t0=mean(t_obs−τ). Δεν πρόκειται για νέα εκπαίδευση ή εφαρμογή άλλου αλγορίθμου στο αποθηκευμένο μοντέλο.</p>')
    body.append(table(['Σταθερές θέσεις','Εντός παλαιών ορίων','RMSE ms','Σφάλμα S %'],rows))
    body.append('<p>Οι παραπάνω συγκεκριμένοι συνδυασμοί ελέγχθηκαν επίσης με την αμετάβλητη candidate και διαδοχικά commits σε προσωρινό μοντέλο: είναι συνεπείς λύσεις ακτίνων, με όλα τα a_ray=0 και αμετάβλητο S_ref. Δεν αποτελούν νέο αποτέλεσμα Optuna και δεν αντικαθιστούν κανένα αποθηκευμένο μοντέλο. Δείχνουν ότι η προηγούμενη μικρή αναζήτηση δεν εξάντλησε τις εφικτές λύσεις του ίδιου objective.</p>')
    body.append('<h2>Περιορισμοί του πειράματος και του κριτηρίου</h2><ul><li>Δύο events × δύο σταθμοί = τέσσερις αφίξεις. Αναζητούνται οκτώ χωροχρονικές παράμετροι και τέσσερις παράμετροι ακτίνων.</li><li>Το objective είναι η συμφωνία αφίξεων. Το γνωστό S_true χρησιμοποιείται μόνο στην αξιολόγηση, όχι στην επιλογή του trial μέσα σε κάθε study.</li><li>Η γεννήτρια είναι ομαλή Gaussian μεταβολή ανά voxel. Η εκτίμηση περιορίζεται σε ένα scalar ανά ακτίνα και στους μέσους τους· δεν είναι η ίδια παραμετρική οικογένεια.</li><li>Τα συγκριτικά συνθετικά κάνουν μία κοινή αναζήτηση πηγής/ακτίνων ανά event. Το κανονικό workflow έχει αρχικό εντοπισμό πηγής με σταθερό S, χωριστή εκτίμηση ακτίνων και ουρά επανεπεξεργασίας.</li><li>Το ιστορικό experiment_four δηλώνει passed όταν υπάρχει ενεργή ακτίνα σε κάθε σειρά· αυτό δεν πιστοποιεί βελτίωση της φυσικής ανάκτησης.</li></ul>')
    body.append('<h2>Αριθμητική επαλήθευση</h2><p>Μέγιστη διαφορά αναπαραγωγής archived scores: '+str(report['replay']['score_replay_max_difference'])+'. Ακριβής αναπαραγωγή τελικού checkpoint: '+str(report['replay']['final_checkpoint_reproduced'])+'. S_true και αληθινοί χωροχρόνοι αναπαράγουν τις αφίξεις με RMSE '+str(report['controls']['true_model_regenerates_observations']['rmse_ms'])+' ms.</p>')
    body.append('<p>Η διαγνωστική προβολή σε σταθερές αληθινές ακτίνες και ο τοπικός Jacobian αναφέρονται στο JSON με τους περιορισμούς τους. Δεν χρησιμοποιήθηκαν για καμία ενημέρωση μοντέλου.</p>')
    body.append('<h2>Συμπεράσματα από τα συγκεκριμένα δεδομένα</h2><ul><li>Αναπαράχθηκαν ακριβώς τα αποθηκευμένα scores και το τελικό πεδίο: η αύξηση σφάλματος δεν προκύπτει από τον υπολογισμό του ποσοστού.</li><li>Ο πρώτος επιλεγμένος χωροχρόνος και οι βραδύτητες αλληλοαντισταθμίζονται στους χρόνους. Η πραγματική πηγή και το πεδίο δεν προσδιορίζονται από δύο αφίξεις ανά event.</li><li>Ο μικρός προϋπολογισμός 24 attempts στο πρώτο event και ο τερματισμός μετά από 15 attempts στο δεύτερο δεν βρήκαν ούτε μια συγκεκριμένη, αριθμητικά ελεγμένη καλύτερη λύση με σταθερό S_ref.</li><li>Η συνθετική Gaussian αλήθεια δεν αναπαρίσταται ακριβώς με έναν σταθερό αριθμό ανά ακτίνα στη διαγνωστική σταθερή γεωμετρία. Αυτό περιορίζει την ανάκτηση, αλλά δεν αποδεικνύει ότι η επιδείνωση είναι αναπόφευκτη.</li><li>Η έλλειψη επανεπεξεργασίας στο συγκριτικό synthetic loop αφήνει προηγούμενο event προς έλεγχο. Δεν αποτελεί πλήρη δοκιμή σύγκλισης του κανονικού workflow.</li><li>Το S_true με την αληθινή πηγή αναπαράγει τις αφίξεις και η incremental/full λύση ταυτίζεται στα ελεγμένα στάδια. Δεν βρέθηκε ένδειξη ότι η συγκεκριμένη επιδείνωση προέρχεται από λάθος forward δεδομένα ή από τη δυναμική επισκευή της Eikonal.</li></ul>')
    body.append('<img src="recovery_vs_objective.png" alt="Αποθηκευμένα scores και πραγματικό σφάλμα S"><p><a href="report.json">Πλήρης αριθμητική αναφορά</a> · <a href="trial_replay.csv">Αποδεκτά trials</a></p></html>')
    path.write_text('\n'.join(body),encoding='utf-8')


def figures(report: dict, folder: Path) -> None:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    rows=report['replay']['archived_completed_trials']
    for j in (0,1):
        selected=[r for r in rows if r['event_id']==f'multiple_{j}']
        axes[j].scatter([r['score'] for r in selected],[r['common_ray_error_percent'] for r in selected])
        winner=min(selected,key=lambda r:r['score'])
        axes[j].scatter([winner['score']],[winner['common_ray_error_percent']],marker='*',s=160,c='red',label='Selected trial')
        axes[j].axhline(report['replay']['stages'][j]['field']['common_ray_error_percent'],ls='--',c='black',label='Base model error')
        axes[j].set_xscale('log');axes[j].set_xlabel('Archived objective (s²)')
        axes[j].set_ylabel('Relative S error in common ray region (%)');axes[j].set_title(f'Event {j}');axes[j].legend()
    fig.tight_layout();fig.savefig(folder/'recovery_vs_objective.png',dpi=160);plt.close(fig)


def main(argv=None) -> int:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,default=DEFAULT_SOURCE)
    parser.add_argument('--output',type=Path)
    args=parser.parse_args(argv);source=args.source.resolve()
    config=yaml.safe_load((source/'configuration.yaml').read_text())
    if config['voxel_averaging']['mode']!='arithmetic' or config['spatial_smoothing']['lambda']!=0:
        raise ValueError('This diagnosis targets the archived arithmetic lambda=0 case')
    original_files=list(source.rglob('*'))
    original_files=[p for p in original_files if p.is_file()]
    original_files.extend(p for p in (ROOT/'incremental_eikonal_inversion').rglob('*.py') if 'outputs' not in p.parts)
    hashes={str(p):sha(p) for p in original_files}
    folder=args.output or create_run(config,prefix='DIAG_RECOVERY');folder.mkdir(parents=True,exist_ok=True)
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(levelname)s %(message)s',
        handlers=[logging.FileHandler(folder/'diagnosis.log'),logging.StreamHandler()],force=True)
    start=time.perf_counter();grid,truth_a,events,truth_h=truth_problem(config,'smooth')
    truth=grid.minimum+(grid.maximum-grid.minimum)*expit(truth_a)
    with h5py.File(source/'result.hd5','r') as archive:
        np.testing.assert_array_equal(truth_a,archive['truth_a'][:])
        np.testing.assert_array_equal(grid.centers,archive['grid/centers'][:])
    solver=Eikonal(grid,config['solver']);mask=np.zeros(grid.shape,bool)
    for event in events:
        h=truth_h[event.id]
        for ray in extract(solver,solver.solve(truth,h.xyz),event,h,{sid:0. for sid in event.stations},config['rays']):
            mask.ravel()[list(ray.lengths)]=True
    report=dict(source=str(source),output=str(folder),new_optuna_searches=0,real_data_used=False,
                config_id=config['config_id'],common_voxel_ids=np.flatnonzero(mask).tolist(),
                algorithm_modified=False,input_hashes_before=hashes)
    report['replay'],states,trials,selected=replay(events,truth_h,truth_a,truth,mask,grid,config,source,folder)
    logging.info('Exact replay complete; evaluating frozen-model controls')
    report['controls']=controls(states,truth,truth_a,events,truth_h,mask,config)
    report['representability']=representability(grid,truth_a,truth,events,truth_h,mask,config)
    report['first_event_local_jacobian']=jacobian_check(states[0],events[0],truth_h,selected[0],{e.id:e for e in events},config)
    report['source_files_unchanged']=all(sha(Path(p))==digest for p,digest in hashes.items())
    if not report['source_files_unchanged']:raise RuntimeError('Source file changed during diagnosis')
    report['wall_s']=time.perf_counter()-start
    (folder/'report.json').write_text(json.dumps(report,indent=2))
    with (folder/'trial_replay.csv').open('w',newline='') as stream:
        rows=report['replay']['archived_completed_trials']
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    (folder/'source_configuration.yaml').write_text((source/'configuration.yaml').read_text())
    figures(report,folder);report_html(report,folder/'report.html')
    print(folder/'report.html',flush=True)
    return 0


if __name__=='__main__':raise SystemExit(main())
