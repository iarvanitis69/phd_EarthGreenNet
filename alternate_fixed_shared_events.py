"""Alternate the two synthetic events with fixed shared a and spacetime retries.

Loads the actual selected 3.22% constrained field, rather than reconstructing an
ordinary mean at the three locked cells. All accepted updates must strictly
reduce the common two-event objective. Original numerical modules are unchanged.
Own atomic checkpoints allow continuation after each completed event visit.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from dataclasses import replace
from datetime import datetime
from math import fsum
import hashlib
import html
import json
import logging
from pathlib import Path
import time

import h5py
import numpy as np
import optuna
from scipy.special import expit
import yaml

from reprocess_fixed_shared_synthetic import FixedSharedState, evaluate_field, invariant_checks, sha
from retry_oscillatory_spacetime import retry_phase, evaluate_proposal, BETAS, hypothesis_dict
from incremental_eikonal_inversion.compare_smoothing import truth_problem, state_id
from incremental_eikonal_inversion.data import Hypothesis
from incremental_eikonal_inversion.eikonal import Eikonal
from incremental_eikonal_inversion.search import bounds, narrowed, suggest
from incremental_eikonal_inversion.state import ModelState, Ray
from incremental_eikonal_inversion.storage import create_run
from incremental_eikonal_inversion.verification import code_id
from new_idea_eikonal.spacetime.stopping import TrialStopping

ROOT=Path(__file__).resolve().parent
DEFAULT_SOURCE=ROOT/'incremental_eikonal_inversion/outputs/2026_12_06_12_23_02_SPACETIME_RETRY'


class WorkingFixedState(FixedSharedState):
    """Committed constrained state; raw ray votes never overwrite locked a."""
    def __init__(self,grid,config,fixed_mask,fixed_values,rays,hypotheses,version=0,ever=None):
        ModelState.__init__(self,grid,config)
        self.fixed_mask=np.asarray(fixed_mask,dtype=bool).copy()
        self.fixed_a=np.zeros(grid.shape);self.fixed_a[self.fixed_mask]=fixed_values
        self.fixed_mask.setflags(write=False);self.fixed_a.setflags(write=False)
        self.rays={rid:r.copied() for rid,r in rays.items()}
        self.hypotheses={eid:h.copied() for eid,h in hypotheses.items()}
        self.version=version
        if ever is not None:self.ever_traversed=np.asarray(ever,dtype=bool).copy()
        for rid,ray in self.rays.items():
            if rid!=ray.id:raise ValueError('Ray identity mismatch')
            for cell,length in ray.lengths.items():
                self.voxel_rays.setdefault(cell,{})[rid]=ray.contribution
                self.voxel_lengths.setdefault(cell,{})[rid]=length
        for cell,values in self.voxel_rays.items():
            self.N.flat[cell]=len(values)
            self.A.flat[cell]=fsum(values.values())
            self.W.flat[cell]=fsum(self.voxel_lengths[cell].values())
            self.ever_traversed.flat[cell]=True
            if not self.fixed_mask.flat[cell]:self.a.flat[cell]=self.a_data.flat[cell]=self.A.flat[cell]/self.N.flat[cell]
        self.a[self.fixed_mask]=self.fixed_a[self.fixed_mask]
        self.a_data[self.fixed_mask]=self.fixed_a[self.fixed_mask]
        self.cell_version.fill(version)
        self.validate()

    def validate(self):
        """Validate contribution counts/sums; fixed values are explicit constraints."""
        for cell in range(self.a.size):
            votes=self.voxel_rays.get(cell,{})
            assert self.N.flat[cell]==len(votes)
            np.testing.assert_allclose(self.A.flat[cell],fsum(votes.values()),rtol=0,atol=1e-12)
            if self.fixed_mask.flat[cell]:
                assert self.a.flat[cell]==self.fixed_a.flat[cell]
                assert self.a_data.flat[cell]==self.fixed_a.flat[cell]
            else:
                expected=fsum(votes.values())/len(votes) if votes else 0.
                np.testing.assert_allclose(self.a.flat[cell],expected,rtol=0,atol=1e-12)
            for rid,value in votes.items():
                assert self.rays[rid].lengths[cell]==self.voxel_lengths[cell][rid]
                assert value==self.rays[rid].contribution

    def accept(self,result,config,event_id):
        """Create a new committed revision; all trials keep their old immutable base."""
        assert result.transaction.base is self
        rays=dict(self.rays);rays.update(result.transaction.rays)
        hypotheses=dict(self.hypotheses);hypotheses[event_id]=result.hypothesis.copied()
        ever=self.ever_traversed.copy()
        if result.transaction.traversed:ever.ravel()[list(result.transaction.traversed)]=True
        new=WorkingFixedState(self.grid,config,self.fixed_mask,self.fixed_a[self.fixed_mask],rays,
                              hypotheses,self.version+1,ever)
        ids=np.arange(self.a.size)
        np.testing.assert_allclose(new.a.ravel(),result.transaction.overlay_a(ids),rtol=0,atol=1e-14)
        np.testing.assert_array_equal(new.a[self.fixed_mask],self.fixed_a[self.fixed_mask])
        return new


def load_state(path,grid,config,events,solver):
    """Read original constrained exports or this script's atomic checkpoints."""
    with h5py.File(path,'r') as h:
        for key in ('centers','origin','spacing','minimum','maximum','reference'):
            np.testing.assert_array_equal(h['grid/'+key][:],getattr(grid,key))
        fixed=h['fixed_constraint/mask'][:].astype(bool);values=h['fixed_constraint/a_values'][:]
        hypotheses={g.attrs['event_id']:Hypothesis(g['xyz'][:],float(g.attrs['t0'])) for g in h['events'].values()}
        rays={};slow=h['model/slowness'][:];by_id={e.id:e for e in events}
        for g in h['rays'].values():
            eid=g.attrs['event_id'];sid=g.attrs['station_id'];event=by_id[eid];hyp=hypotheses[eid]
            field=solver.solve(slow,hyp.xyz);j=event.stations.index(sid)
            tau=float(solver.sample(field,event.receivers)[j]);ids=g['voxel_ids'][:]
            ray=Ray(eid,sid,float(g.attrs['a_ray']),g['path'][:],
                dict(zip(ids.tolist(),g['lengths_km'][:].tolist())),tau,hyp.t0+tau-event.observed[j],field.key,
                {int(c):float(slow.flat[c]) for c in ids})
            rays[ray.id]=ray
        metadata=json.loads(h.attrs.get('progress','{}'))
        state=WorkingFixedState(grid,config,fixed,values,rays,hypotheses,int(h.attrs.get('version',0)),
            h['model/ever_traversed'][:] if 'ever_traversed' in h['model'] else None)
        np.testing.assert_allclose(state.a,h['model/a'][:],rtol=0,atol=1e-14)
        np.testing.assert_allclose(state.slowness,slow,rtol=0,atol=1e-15)
    return state,metadata


def checkpoint(path,state,config,progress,truth,masks):
    temporary=path.with_suffix('.tmp.hd5')
    with h5py.File(temporary,'w') as h:
        h.attrs.update(schema='alternating_fixed_shared_v1',version=state.version,config_id=config['config_id'],
                       progress=json.dumps(progress),distance_unit='km',slowness_unit='s/km',time_unit='s')
        g=h.create_group('grid')
        for key in ('centers','origin','spacing','depth','reference','minimum','maximum'):
            g.create_dataset(key,data=getattr(state.grid,key))
        for key in ('a','a_data','A','W','N','ever_traversed'):
            h.create_dataset('model/'+key,data=getattr(state,key))
        h.create_dataset('model/slowness',data=state.slowness)
        h.create_dataset('model/velocity',data=1/state.slowness)
        h.create_dataset('model/truth',data=truth)
        h.create_dataset('fixed_constraint/mask',data=state.fixed_mask)
        h.create_dataset('fixed_constraint/a_values',data=state.fixed_a[state.fixed_mask])
        for key,value in masks.items():h.create_dataset('evaluation_masks/'+key,data=value)
        for j,ray in enumerate(state.rays.values()):
            r=h.create_group('rays/'+str(j));r.attrs.update(event_id=ray.event_id,station_id=ray.station_id,a_ray=ray.contribution)
            r.create_dataset('path',data=ray.path);r.create_dataset('voxel_ids',data=list(ray.lengths))
            r.create_dataset('lengths_km',data=list(ray.lengths.values()))
        for j,(eid,hyp) in enumerate(state.hypotheses.items()):
            e=h.create_group('events/'+str(j));e.attrs.update(event_id=eid,t0=hyp.t0);e.create_dataset('xyz',data=hyp.xyz)
        h.flush()
    temporary.replace(path)


def assess(state,events,true_h,truth,masks,solver):
    return evaluate_field(state.slowness,state.hypotheses,events,true_h,truth,masks,solver)


def common_score(assessment):
    return float(sum(e['mse_s2'] for e in assessment['events']))


def visit(state,event,events,config,solver,folder,baseline_score):
    folder.mkdir(parents=True,exist_ok=True)
    by_id={e.id:e for e in events};identity=state_id(state)
    original=bounds(solver,event,config);local=narrowed(original,state.hypotheses[event.id],config,state.grid)
    sampler=optuna.samplers.TPESampler(seed=config['seed'],n_startup_trials=config['search']['startup_trials'])
    study=optuna.create_study(study_name='primary',storage=f'sqlite:///{folder/"study.sqlite3"}',
        sampler=sampler,direction='minimize')
    previous=state.hypotheses[event.id]
    previous_params={sid:state.rays[event.id,sid].contribution for sid in event.stations}
    warm=dict(zip(('X','Y','Z'),map(float,previous.xyz)));warm['t0']=previous.t0
    warm.update({f'a_{j}':previous_params[sid] for j,sid in enumerate(event.stations)})
    study.enqueue_trial(warm)
    tau=solver.sample(solver.solve(state,previous.xyz),event.receivers)
    corrected=dict(warm);corrected['t0']=float(np.clip(np.mean(event.observed-tau),local.time_lower,local.time_upper))
    if corrected['t0']!=warm['t0']:study.enqueue_trial(corrected)
    stop=TrialStopping(config['search']['local_trials'],1,config['search']['local_no_improvement_patience'],
                       config['search']['minimum_relative_loss_improvement'],target_loss=config['search']['target_mse_s2'])
    best=None;best_score=baseline_score;best_reference=None;rows=[];cases=[];feasible_scores={}
    start=time.perf_counter()

    def objective(trial):
        nonlocal best,best_score,best_reference
        h=suggest(trial,local);low,high=config['search']['ray_a_bounds']
        params={sid:trial.suggest_float(f'a_{j}',low,high) for j,sid in enumerate(event.stations)}
        row,result=evaluate_proposal(state,event,h,params,by_id,solver,config)
        row['number']=trial.number;rows.append(row);trial.set_user_attr('evaluation',row)
        assert state_id(state)==identity
        if result is not None:
            feasible_scores[trial.number]=result.score
            if result.score<best_score:
                best=result;best_score=result.score;best_reference=dict(kind='primary',trial=trial.number)
            return result.score
        if row['convergence_state']=='cycle':
            anchor=best.hypothesis.copied() if best else previous.copied()
            anchor_params=dict(best.parameters) if best else dict(previous_params)
            reference=best_score
            case=dict(parent_trial=trial.number,reference_score=reference,anchor=hypothesis_dict(anchor),
                      anchor_reference=deepcopy(best_reference),accepted=False,phases=[])
            for beta in BETAS:
                phase,solution=retry_phase(state,event,h,params,anchor,anchor_params,reference,beta,trial.number,
                    by_id,solver,config,folder/'retries'/f'trial_{trial.number:02d}'/f'beta_{beta:g}',original,local)
                case['phases'].append(phase)
                if solution is not None:
                    assert solution.score<reference and solution.score<baseline_score
                    best=solution;best_score=solution.score
                    best_reference=dict(kind='retry',parent_trial=trial.number,beta=beta,subtrial=phase['selected_subtrial'])
                    case.update(accepted=True,beta=beta,score=solution.score)
                    feasible_scores[trial.number]=solution.score
                    break
                if phase['cyclic_attempts']==0:break
            cases.append(case);trial.set_user_attr('retry',case)
        raise optuna.TrialPruned(row['convergence_state'])

    def callback(study,trial):
        if trial.number in feasible_scores:stop.observe(feasible_scores[trial.number])
        partial=dict(primary_evaluations=rows,retries=cases,best_accepted_score=best_score,
                     baseline_score=baseline_score,accepted_improvement=best is not None)
        (folder/'progress.json').write_text(json.dumps(partial,indent=2))
        if stop.reason is not None:study.stop()

    study.optimize(objective,n_trials=config['search']['local_trials'],callbacks=[callback])
    phases=[p for case in cases for p in case['phases']]
    report=dict(event_id=event.id,baseline_score=baseline_score,best_score=best_score,
        accepted_improvement=best is not None,best_reference=best_reference,
        primary_attempts=len(rows),primary_cycles=sum(r['convergence_state']=='cycle' for r in rows),
        primary_budget_exhausted=sum(r['convergence_state']=='iteration_budget_exhausted' for r in rows),
        retry_cases=len(cases),retry_successes=sum(c['accepted'] for c in cases),
        extra_attempts=sum(p['attempts'] for p in phases),extra_cycles=sum(p['cyclic_attempts'] for p in phases),
        extra_budget_exhausted=sum(p['budget_exhausted_attempts'] for p in phases),
        wall_s=time.perf_counter()-start,primary_evaluations=rows,retries=cases,
        local_bounds=dict(lower=local.lower.tolist(),upper=local.upper.tolist(),t0=[local.time_lower,local.time_upper]))
    if best:
        report['selected']=dict(xyz=best.hypothesis.xyz.tolist(),t0=best.hypothesis.t0,parameters=best.parameters,
            score=best.score,losses=best.losses,geometry_passes=best.geometry_passes)
    assert state_id(state)==identity
    (folder/'report.json').write_text(json.dumps(report,indent=2))
    return best,report


def html_report(progress,folder):
    def table(headers,rows):
        return '<table><tr>'+''.join('<th>'+html.escape(str(x))+'</th>' for x in headers)+'</tr>'+''.join(
            '<tr>'+''.join('<td>'+html.escape(str(x))+'</td>' for x in row)+'</tr>' for row in rows)+'</table>'
    body=['<!doctype html><html lang="el"><meta charset="utf-8"><title>Εναλλασσόμενη επανεπεξεργασία</title>',
        '<style>body{font:16px/1.5 system-ui;max-width:1300px;margin:32px auto;padding:0 20px}table{border-collapse:collapse;width:100%;margin:24px 0}th,td{border:1px solid #ccd4dd;padding:7px}th{background:#edf4f8}img{max-width:100%}</style>',
        '<h1>Εναλλασσόμενη επανεπεξεργασία των δύο συνθετικών events</h1>',
        '<p>Αφετηρία το πραγματικά αποθηκευμένο constrained πεδίο 3,22%. Πρώτα multiple_1 και μετά multiple_0, εναλλάξ. Τα ίδια τρία κοινά voxels είναι σταθερά σε κάθε trial και κάθε επίσκεψη. Ίδια sigmoid, όρια S, παραμετροποίηση ανά ακτίνα, Optuna TPE και forward Eikonal. Χωρίς χωρική εξομάλυνση. Δοκιμές β=0.5,0.25,0.125,0.0625 μόνο σε επιβεβαιωμένους κύκλους.</p>',
        '<p>Κατάσταση: '+html.escape(progress['status'])+'. Όριο ουσιαστικής μείωσης ανά πλήρη γύρο: '+str(100*progress['relative_tolerance'])+'%. Ένας πλήρης γύρος περιλαμβάνει και τα δύο events. Αποδοχή ενημέρωσης μόνο με αυστηρά μικρότερο κοινό objective.</p>']
    rows=[]
    for label,assessment in [('initial reference',progress['reference_initial']),('start 3.22%',progress['initial'])]+[(str(r['visit'])+' '+r['event_id'],r['assessment']) for r in progress['history']]:
        rows.append([label,assessment['slowness']['common_true_25']['relative_error_percent'],
            assessment['slowness']['fixed_shared']['relative_error_percent'],assessment['slowness']['remaining_of_25']['relative_error_percent'],
            assessment['arrivals']['rmse_ms'],*[e['rmse_ms'] for e in assessment['events']],
            *[e['hypocenter_error_m'] for e in assessment['events']],*[e['absolute_origin_error_ms'] for e in assessment['events']]])
    body.append(table(['Στάδιο','S στα 25 %','S κλειδωμένα %','S στα υπόλοιπα 22 %','Συνολικό RMSE ms',
        'Event 0 RMSE ms','Event 1 RMSE ms','Υπόκεντρο 0 m','Υπόκεντρο 1 m','t0 0 ms','t0 1 ms'],rows))
    rows=[[r['round'],r['score_before'],r['score_after'],r['relative_decrease'],r['accepted_visits'],r['max_abs_delta_a']] for r in progress['rounds']]
    body.append(table(['Γύρος','Objective πριν s²','Objective μετά s²','Σχετική μείωση','Αποδεκτές επισκέψεις','Max |Δa|'],rows))
    rows=[[r['visit'],r['event_id'],r['accepted'],r['primary_attempts'],r['primary_cycles'],r['extra_attempts'],r['extra_cycles'],r['retry_successes'],r['wall_s']] for r in progress['history']]
    body.append(table(['Επίσκεψη','Event','Ενημέρωση','Αρχικά attempts','Κύκλοι','Πρόσθετα attempts','Πρόσθετοι κύκλοι','Αποδεκτά retries','s'],rows))
    body.append('<p>Σταθεροποίηση του loss δεν συνεπάγεται μοναδική ή σωστή ανάκτηση. Οι αληθινές τιμές χρησιμοποιούνται αποκλειστικά για την αξιολόγηση. Τα μικρά συνθετικά έχουν μόλις τέσσερις αφίξεις. Το όριο κόστους δηλώνεται χωριστά και δεν παρουσιάζεται ως σύγκλιση.</p>')
    body.append('<img src="alternating_progress.png" alt="Κοινό loss και ανάκτηση ανά επίσκεψη"><p><a href="report.json">Αναλυτική αναφορά</a> · <a href="checkpoint.hd5">Checkpoint συνέχισης</a></p></html>')
    (folder/'report.html').write_text('\n'.join(body),encoding='utf-8')


def figures(progress,folder):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    rows=[progress['initial']]+[r['assessment'] for r in progress['history']]
    x=np.arange(len(rows));fig,axes=plt.subplots(1,3,figsize=(14,4))
    axes[0].plot(x,[r['slowness']['common_true_25']['relative_error_percent'] for r in rows],'o-')
    axes[0].axhline(progress['reference_initial']['slowness']['common_true_25']['relative_error_percent'],c='black',ls='--',label='Initial reference')
    axes[0].set_ylabel('Relative S error in common 25 voxels (%)');axes[0].legend()
    axes[1].plot(x,[r['arrivals']['rmse_ms'] for r in rows],'o-');axes[1].set_yscale('log');axes[1].set_ylabel('All-event arrival RMSE (ms)')
    for j in (0,1):axes[2].plot(x,[r['events'][j]['hypocenter_error_m'] for r in rows],'o-',label=f'Event {j}')
    axes[2].set_ylabel('Hypocenter error (m)');axes[2].legend()
    for ax in axes:ax.set_xlabel('Completed event visits (0 = input)');ax.grid(alpha=.3)
    fig.tight_layout();fig.savefig(folder/'alternating_progress.png',dpi=160);plt.close(fig)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,default=DEFAULT_SOURCE)
    parser.add_argument('--output',type=Path)
    parser.add_argument('--resume',type=Path)
    parser.add_argument('--max-rounds',type=int,default=20,help='Cost guard; hitting it is not convergence')
    args=parser.parse_args(argv)
    if args.max_rounds<1:raise ValueError('Need a positive round cost guard')
    source=args.source.resolve();original_parent=json.loads((source/'report.json').read_text())
    config=yaml.safe_load((source/'configuration.yaml').read_text())
    if config['processing']['affected_events_weight']!=1.:raise ValueError('Common order-invariant objective requires the saved weight 1')
    config=deepcopy(config);config['alternating_diagnostic']=dict(source=str(source),order=['multiple_1','multiple_0'],
        acceptance='stable strict decrease of common two-event objective',
        round_relative_tolerance=config['search']['minimum_relative_loss_improvement'])
    config['config_id']=hashlib.sha256(json.dumps({k:v for k,v in config.items() if k!='config_id'},sort_keys=True).encode()).hexdigest()
    folder=args.resume or args.output or create_run(config,prefix='ALTERNATING_FIXED_SHARED')
    folder=folder.resolve();folder.mkdir(parents=True,exist_ok=True)
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(levelname)s %(message)s',
        handlers=[logging.FileHandler(folder/'alternating.log'),logging.StreamHandler()],force=True)
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    grid,truth_a,events,true_h=truth_problem(config,'smooth');solver=Eikonal(grid,config['solver'])
    truth=grid.minimum+(grid.maximum-grid.minimum)*expit(truth_a)
    with h5py.File(source/'constrained_result.hd5','r') as h:
        masks={key:value[:].astype(bool) for key,value in h['evaluation_masks'].items()}
    ckpt=folder/'checkpoint.hd5';core_before=code_id();start=time.perf_counter()
    if args.resume:
        stored=yaml.safe_load((folder/'configuration.yaml').read_text())
        if stored['config_id']!=config['config_id']:raise ValueError('Resume configuration differs')
        state,progress=load_state(ckpt,grid,config,events,solver)
        if progress['status'] in ('no_acceptable_improvement','loss_stabilized'):print(folder/'report.html');return 0
        if args.max_rounds<=len(progress['rounds']):raise ValueError('Increase --max-rounds to continue past the cost guard')
        progress['status']='running'
    else:
        state,_=load_state(source/'constrained_result.hd5',grid,config,events,solver)
        initial=assess(state,events,true_h,truth,masks,solver)
        np.testing.assert_allclose(initial['slowness']['common_true_25']['relative_error_percent'],
                                   original_parent['after']['slowness']['common_true_25']['relative_error_percent'],rtol=0,atol=1e-12)
        progress=dict(status='running',source=str(source),config_id=config['config_id'],history=[],rounds=[],
            initial=initial,reference_initial=original_parent['initial'],relative_tolerance=config['search']['minimum_relative_loss_improvement'],
            completed_visits=0,wall_s=0.,source_hashes={str(p):sha(p) for p in source.rglob('*') if p.is_file()},
            core_code_id=core_before,fixed_voxel_ids=np.flatnonzero(state.fixed_mask).tolist(),fixed_a=state.fixed_a[state.fixed_mask].tolist())
        progress['invariant_checks']=invariant_checks(state,events,solver)
        (folder/'configuration.yaml').write_text(yaml.safe_dump(config,sort_keys=False))
        checkpoint(ckpt,state,config,progress,truth,masks)
    order=[events[1],events[0]]
    while len(progress['rounds'])<args.max_rounds and progress['status']=='running':
        position=progress['completed_visits']%2
        if position==0:
            current=assess(state,events,true_h,truth,masks,solver)
            progress['round_start_score']=common_score(current)
            progress['round_start_version']=state.version
            progress['round_start_a']=state.a.tolist()
        event=order[position];number=progress['completed_visits']+1
        before=assess(state,events,true_h,truth,masks,solver);before_score=common_score(before)
        logging.info('Visit=%d event=%s round=%d common_loss=%.10g S_error=%.6f%%',number,event.id,
            len(progress['rounds'])+1,before_score,before['slowness']['common_true_25']['relative_error_percent'])
        target=folder/'visits'/f'{number:03d}_{event.id}_{datetime.now().strftime("%H%M%S_%f")}'
        result,details=visit(state,event,events,config,solver,target,before_score)
        if result is not None:
            assert result.score<before_score
            state=state.accept(result,config,event.id)
        assessment=assess(state,events,true_h,truth,masks,solver);after_score=common_score(assessment)
        assert after_score<=before_score+1e-13
        if result is not None:np.testing.assert_allclose(after_score,result.score,rtol=0,atol=1e-12)
        row={key:details[key] for key in ('primary_attempts','primary_cycles','primary_budget_exhausted',
            'extra_attempts','extra_cycles','extra_budget_exhausted','retry_successes','wall_s')}
        row.update(visit=number,event_id=event.id,accepted=result is not None,objective_before=before_score,
                   objective_after=after_score,assessment=assessment,details_file=str(target/'report.json'))
        progress['history'].append(row);progress['completed_visits']+=1
        logging.info('Completed visit=%d accepted=%s common_loss=%.10g S_error=%.6f%% RMSE=%.6fms',
            number,result is not None,after_score,assessment['slowness']['common_true_25']['relative_error_percent'],assessment['arrivals']['rmse_ms'])
        if progress['completed_visits']%2==0:
            decrease=(progress['round_start_score']-after_score)/max(progress['round_start_score'],np.finfo(float).tiny)
            accepted=state.version-progress['round_start_version']
            round_row=dict(round=len(progress['rounds'])+1,score_before=progress['round_start_score'],score_after=after_score,
                relative_decrease=decrease,accepted_visits=accepted,
                max_abs_delta_a=float(np.max(abs(state.a-np.asarray(progress['round_start_a'])))))
            progress['rounds'].append(round_row)
            if accepted==0:progress['status']='no_acceptable_improvement'
            elif decrease<progress['relative_tolerance']:progress['status']='loss_stabilized'
        progress['wall_s']+=time.perf_counter()-start;start=time.perf_counter()
        progress['max_rounds_guard']=args.max_rounds
        checkpoint(ckpt,state,config,progress,truth,masks)
        (folder/'report.json').write_text(json.dumps(progress,indent=2))
        figures(progress,folder);html_report(progress,folder)
    if progress['status']=='running':progress['status']='cost_guard_reached'
    progress['final']=assess(state,events,true_h,truth,masks,solver)
    progress['source_unchanged']=all(sha(Path(p))==digest for p,digest in progress['source_hashes'].items())
    progress['production_code_unchanged']=code_id()==core_before==progress['core_code_id']
    progress['fixed_values_unchanged']=np.array_equal(state.a[state.fixed_mask],np.asarray(progress['fixed_a']))
    assert progress['source_unchanged'] and progress['production_code_unchanged'] and progress['fixed_values_unchanged']
    progress['wall_s']+=time.perf_counter()-start
    checkpoint(ckpt,state,config,progress,truth,masks)
    (folder/'report.json').write_text(json.dumps(progress,indent=2));figures(progress,folder);html_report(progress,folder)
    print(folder/'report.html',flush=True)
    return 0


if __name__=='__main__':raise SystemExit(main())
