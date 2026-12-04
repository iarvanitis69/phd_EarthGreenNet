"""One persistent TPE study per (epoch,event), immutable base, independent trials."""
from __future__ import annotations
from datetime import timedelta
import hashlib
import json
from pathlib import Path
import pickle
import os
import optuna
import numpy as np
from .hypoinverse import Hypothesis, utc
from .search_bounds import build_region
from ..training.trial_runner import run_trial
from ..training.checkpoint import save,load,atomic_json,field_hash

def search(folder: Path,event,base,previous,events_by_id,forward,method,config):
    folder.mkdir(parents=True,exist_ok=True)
    base=np.array(base,copy=True);base.flags.writeable=False
    context=dict(base_hash=field_hash(base),previous={eid:dict(xyz=h.xyz,t0=h.t0) for eid,h in previous.items()})
    context_text=json.dumps(context,sort_keys=True,default=lambda a:a.tolist())
    context_id=hashlib.sha256(context_text.encode()).hexdigest()
    if (folder/'context.json').exists():
        if json.loads((folder/'context.json').read_text())['id']!=context_id:raise RuntimeError('Study context changed; refuse cross-base resume')
    else:
        atomic_json(folder/'context.json',dict(id=context_id,**context))
        save(folder/'base.npz',base,dict(context_id=context_id))
    region=build_region(forward,event,config)
    atomic_json(folder/'region.json',vars(region))
    # Trusted local pickle only: restores TPE RNG, including adaptive sampling history.
    sampler_path=folder/'sampler.pickle'
    if sampler_path.exists():
        with sampler_path.open('rb') as stream:sampler=pickle.load(stream)
    else:sampler=optuna.samplers.TPESampler(seed=config['seed'],n_startup_trials=config['search']['startup_trials'])
    study=optuna.create_study(study_name='spacetime',sampler=sampler,direction='minimize',
                              storage='sqlite:///'+str((folder/'study.sqlite3').resolve()),load_if_exists=True)
    h=event.reference
    reference_params=dict(X=float(h.xyz[0]),Y=float(h.xyz[1]),Z=float(h.xyz[2]),t0=float(h.t0))
    for trial in study.get_trials(deepcopy=False):
        if trial.state==optuna.trial.TrialState.RUNNING:
            # Interrupted inner SciPy optimization is deliberately restarted from the
            # SAME frozen base; completed trials and selected event fields are retained.
            study._storage.set_trial_state_values(trial._trial_id,optuna.trial.TrialState.FAIL)
            if trial.user_attrs.get('recorded_origin'):
                study.enqueue_trial(reference_params,user_attrs={'recorded_origin':True})
            elif set(trial.params)=={'X','Y','Z','t0'}:study.enqueue_trial(trial.params)
    if not study.trials:
        study.enqueue_trial(reference_params,user_attrs={'recorded_origin':True})
    def objective(trial):
        candidate=region.suggest(trial)
        recorded_origin=trial.user_attrs.get('recorded_origin')
        if recorded_origin and trial.params!=reference_params:
            raise RuntimeError('Recorded-origin trial did not use the recorded parameters')
        trial.set_user_attr('base_hash',context['base_hash'])
        result=run_trial(base,event,candidate,previous,events_by_id,forward,method,config)
        path=folder/f'trial_{trial.number:05d}.npz'
        state=dict(candidate=dict(xyz=candidate.xyz,t0=candidate.t0),score=result.metrics['total'],
                   metrics=result.metrics,history=result.history,termination=result.termination,
                   solves=result.solves,adjoints=result.adjoints,wall_s=result.wall_s,base_hash=context['base_hash'])
        if recorded_origin:
            if result.initial_loss is None:
                raise RuntimeError('Recorded-origin trial did not produce its initial loss')
            state['initial_loss']=result.initial_loss
            trial.set_user_attr('initial_loss',result.initial_loss)
        save(path,result.a,state)
        trial.set_user_attr('artifact',path.name)
        return result.metrics['total']
    def persist_sampler(study,trial):
        temporary=sampler_path.with_suffix('.tmp')
        with temporary.open('wb') as stream:pickle.dump(study.sampler,stream)
        os.replace(temporary,sampler_path)
    origin_trials=[t for t in study.trials if t.user_attrs.get('recorded_origin')]
    if origin_trials:
        baseline=next((t for t in origin_trials if t.state==optuna.trial.TrialState.COMPLETE),None)
        if baseline is None:
            if not any(t.state==optuna.trial.TrialState.WAITING for t in origin_trials):
                study.enqueue_trial(reference_params,user_attrs={'recorded_origin':True})
            study.optimize(objective,n_trials=1,callbacks=[persist_sampler])
            baseline=study.trials[-1]
            if not baseline.user_attrs.get('recorded_origin') or baseline.state!=optuna.trial.TrialState.COMPLETE:
                raise RuntimeError('Recorded-origin trial must complete before spacetime search')
        atomic_json(folder/'initial_loss.json',dict(trial=baseline.number,params=baseline.params,
                    initial_loss=baseline.user_attrs['initial_loss'],score=baseline.value))
        if config['search']['fixed_candidates_json']:
            schedules=json.loads(Path(config['search']['fixed_candidates_json']).read_text())
            queued=sum('schedule_index' in t.user_attrs for t in study.trials)
            for index,proposal in enumerate(schedules[event.id][queued:],start=queued):
                study.enqueue_trial(proposal,user_attrs={'schedule_index':index})
    target_loss = config['search'].get('target_loss')
    patience = config['search'].get('no_improvement_patience') if target_loss is None else None
    tolerance = config['search'].get('minimum_loss_improvement', 0.)
    startup = config['search']['startup_trials']
    completed = 0
    stagnant = 0
    reference_loss = np.inf
    best_loss = np.inf

    def track_progress(trial):
        nonlocal completed, stagnant, reference_loss, best_loss
        if trial.state != optuna.trial.TrialState.COMPLETE:
            return
        completed += 1
        best_loss = min(best_loss, trial.value)
        if trial.value < reference_loss - tolerance:
            reference_loss = trial.value
            stagnant = 0
        elif completed > startup:
            stagnant += 1

    def reached_target():
        return target_loss is not None and best_loss <= target_loss

    def reached_plateau():
        return patience is not None and stagnant >= patience

    def stop_when_done(study, trial):
        track_progress(trial)
        if reached_target() or reached_plateau():
            study.stop()

    for trial in study.get_trials(deepcopy=False):
        track_progress(trial)
    budget = config['search']['trials']
    if completed < budget and not (reached_target() or reached_plateau()):
        study.optimize(objective, n_trials=budget-completed,
                       callbacks=[persist_sampler, stop_when_done])
    best=study.best_trial
    a,state=load(folder/best.user_attrs['artifact'])
    h=state['candidate'];candidate=Hypothesis(np.asarray(h['xyz']),h['t0'])
    effort=dict(completed_trials=0,failed_trials=0,completed_trial_solves=0,completed_trial_adjoint_calls=0,
                completed_optimizer_wall_s=0.)
    proposals=[]
    for trial in study.get_trials(deepcopy=False):
        if trial.state==optuna.trial.TrialState.COMPLETE:
            effort['completed_trials']+=1
            _,record=load(folder/trial.user_attrs['artifact'])
            effort['completed_trial_solves']+=record['solves']
            effort['completed_trial_adjoint_calls']+=record['adjoints']
            effort['completed_optimizer_wall_s']+=record['wall_s']
            proposals.append(dict(trial.params))
        elif trial.state==optuna.trial.TrialState.FAIL:effort['failed_trials']+=1
    if target_loss is not None:
        effort['target_loss'] = target_loss
    if reached_target():
        effort['search_termination'] = 'target_loss_reached'
    elif reached_plateau():
        effort['search_termination'] = 'loss_plateau'
    else:
        effort['search_termination'] = 'trial_limit'
    anchor = utc(event.anchor_utc)
    state['recorded_hypothesis'] = dict(xyz_km=event.reference.xyz.tolist(), t0_s=event.reference.t0,
                                       origin_time_utc=(anchor+timedelta(seconds=event.reference.t0)).isoformat())
    state['selected_hypothesis'] = dict(xyz_km=candidate.xyz.tolist(), t0_s=candidate.t0,
                                       origin_time_utc=(anchor+timedelta(seconds=candidate.t0)).isoformat())
    state['origin_shift_ms'] = 1000 * (candidate.t0 - event.reference.t0)
    state['study_effort']=effort
    atomic_json(folder/'completed_proposals.json',proposals)
    atomic_json(folder/'selected.json',dict(trial=best.number,**state))
    if config['rays']['export_selected']:
        from ..model.slowness import fields
        from ..gradients.ray_sensitivity import ray_matrix
        s,_=fields(a,forward.grid);tape=forward.field(s,candidate.xyz)
        try:
            L,paths=ray_matrix(forward,tape,event,candidate,config['rays'])
            np.savez_compressed(folder/'selected_rays.npz',length_data=L.data,length_indices=L.indices,
                length_indptr=L.indptr,length_shape=L.shape,points=np.concatenate(paths),offsets=np.cumsum([0]+[len(p) for p in paths]))
        except RuntimeError as error:
            atomic_json(folder/'selected_ray_failure.json',dict(error=str(error),gradient_mode='verified discrete; failed diagnostic rays are not used as gradients'))
    return a.copy(),candidate,state
