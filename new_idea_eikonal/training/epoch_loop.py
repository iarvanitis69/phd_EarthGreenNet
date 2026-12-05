"""Sequential events/epochs; atomic selected-event commits and frozen validation."""
from __future__ import annotations
import json
import logging
from pathlib import Path
import resource
import time
import numpy as np
import h5py
from ..settings import config_id
from ..model.slowness import fields
from ..spacetime.hypoinverse import Hypothesis
from ..forward.eikonal import Forward
from ..evaluation.metrics import evaluate
from .checkpoint import save,load,atomic_json
from .event_loop import process_event

def encode(selected):return {eid:dict(xyz=h.xyz,t0=h.t0) for eid,h in selected.items()}
def decode(selected):return {eid:Hypothesis(np.asarray(h['xyz']),h['t0']) for eid,h in selected.items()}

def pilot_event_ids(splits,config):
    """Select an explicit single training event without changing published splits."""
    selected=config['training'].get('pilot_event_id')
    if selected is not None:
        if selected not in splits['training']:
            raise ValueError(f'Configured pilot_event_id is not an available training event: {selected}')
        if config['training']['pilot_events']!=1:
            raise ValueError('pilot_event_id requires pilot_events: 1')
        training_ids=[selected]
    else:
        training_ids=splits.get('pilot_training',sorted(splits['training']))[:config['training']['pilot_events']]
    validation_ids=sorted(splits['validation'])[:config['training']['pilot_validation_events']]
    if not validation_ids and selected is None:
        raise ValueError('No-validation pilot is supported only with an explicit single pilot_event_id')
    return training_ids,validation_ids

def export_model(path,grid,a):
    """Dense 3-D fields, explicit physical bounds and reference quantities."""
    s,_=fields(a,grid);initial,_=fields(np.zeros(grid.shape),grid)
    with h5py.File(path,'w') as f:
        f.attrs.update(axes='X east,Y north,Z up',distance_unit='km',time_unit='s')
        for key,value in dict(a=a,slowness=s,velocity=1/s,initial_a=np.zeros(grid.shape),initial_slowness=initial,
                              reference_slowness=grid.reference,voxel_depth=grid.depth,voxel_centers=grid.centers,
                              min_slowness=grid.minimum,max_slowness=grid.maximum,
                              slowness_change_percent=100*(s/initial-1),velocity_change_percent=100*(initial/s-1)).items():
            f.create_dataset(key,data=value)

def train(folder: Path,grid,events,splits,config,method,pilot=False):
    """Resume selected events exactly; completed Optuna trials are never rerun."""
    folder.mkdir(parents=True,exist_ok=True);start=time.perf_counter();forward=Forward(grid,config)
    by_id={e.id:e for e in events}
    train_ids=sorted(splits['training']);val_ids=sorted(splits['validation'])
    if pilot:
        train_ids,val_ids=pilot_event_ids(splits,config)
    if not train_ids or (not val_ids and not pilot):raise ValueError('Training and validation events required')
    best_key='best_validation' if val_ids else 'best_training'
    best_path=folder/(best_key+'.npz')
    selection_metric='validation_data_loss' if val_ids else 'training_data_loss_diagnostic_only'
    checkpoint=folder/'checkpoint.npz';identifier=config_id(config)
    if checkpoint.exists():
        a,state=load(checkpoint)
        if state['config_id']!=identifier or state['method']!=method:raise ValueError('Checkpoint/config/kernel mismatch')
        selected=decode(state['selected'])
    else:
        a=np.zeros(grid.shape);selected={};state=dict(epoch=0,event_index=0,selected={},config_id=identifier,method=method,
            random_state=np.random.default_rng(config['seed']).bit_generator.state,history=[],best_validation=None,cumulative_wall_s=0.)
        save(checkpoint,a,state,slowness=fields(a,grid)[0])
    epochs=1 if pilot else config['training']['epochs']
    while state['epoch']<epochs:
        epoch=state['epoch']
        for index in range(state['event_index'],len(train_ids)):
            event=by_id[train_ids[index]]
            logging.info('epoch=%d event=%d/%d id=%s kernel=%s',epoch+1,index+1,len(train_ids),event.id,method)
            event_folder=folder/f'epoch_{epoch:03d}'/event.id
            a,selected,result=process_event(a,event,selected,{eid:by_id[eid] for eid in train_ids},forward,method,config,event_folder)
            state.update(event_index=index+1,selected=encode(selected))
            state['last_trial_effort']=dict(solves=result['solves'],wall_s=result['wall_s'],termination=result['termination'])
            state.setdefault('event_study_effort',{})[str(epoch)+':'+event.id]=result['study_effort']
            save(checkpoint,a,state,slowness=fields(a,grid)[0])
        # Re-evaluate ALL training events at the final common model of this epoch.
        training=evaluate(forward,a,[by_id[eid] for eid in train_ids],selected,config)
        validation=evaluate(forward,a,[by_id[eid] for eid in val_ids],{},config) if val_ids else None
        s,_=fields(a,grid);row=dict(epoch=epoch+1,training=training,validation=validation,
             model_change_percent=dict(min=float((s/grid.reference-1).min()*100),max=float((s/grid.reference-1).max()*100)),
             process_peak_RSS_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
             solves_this_invocation=forward.solves,adjoints_this_invocation=forward.adjoints,
             wall_s_this_invocation=time.perf_counter()-start)
        if config['device']=='gpu':
            import torch
            row['peak_GPU_allocated_mb']=torch.cuda.max_memory_allocated()/1024**2
        state['history'].append(row)
        score=validation['data'] if validation is not None else training['data']
        if state.get(best_key) is None or score<state[best_key]:
            state[best_key]=score;save(best_path,a,dict(selected=encode(selected),epoch=epoch+1,selection_metric=selection_metric))
        state.update(epoch=epoch+1,event_index=0,selected=encode(selected))
        save(checkpoint,a,state,slowness=s)
        atomic_json(folder/'epoch_metrics.json',state['history'])
        export_model(folder/f'model_epoch_{epoch+1:03d}.hd5',grid,a)
    state['cumulative_wall_s']+=time.perf_counter()-start
    save(checkpoint,a,state,slowness=fields(a,grid)[0])
    best_a,best_state=load(best_path)
    # Data sensitivity alone: zero forcing on the regularization rows.
    from ..loss.total_loss import Objective
    sources=decode(best_state['selected'])
    contexts=[(by_id[eid],sources[eid],1/len(train_ids)) for eid in train_ids]
    objective=Objective(forward,contexts,config);r,J,_=objective.linearize(best_a)
    observations=sum(len(by_id[eid].stations) for eid in train_ids)
    rng=np.random.default_rng(config['seed']);diagonal=np.zeros(best_a.size)
    for _ in range(config['evaluation']['sensitivity_probes']):
        z=np.zeros(len(r));z[:observations]=rng.choice([-1.,1.],size=observations)
        diagonal+=J.rmatvec(z)**2/config['evaluation']['sensitivity_probes']
    threshold=config['evaluation']['sensitivity_relative_threshold']*float(diagonal.max())
    np.savez_compressed(folder/'data_sensitivity.npz',diagonal_JtJ_a=diagonal.reshape(grid.shape),
                        significant_voxels=np.count_nonzero(diagonal>threshold),threshold=threshold)
    atomic_json(folder/'final_metrics.json',dict(selected_epoch=best_state['epoch'],epochs=state['history'],
        training_event_ids=train_ids,validation_event_ids=val_ids,validation_evaluated=bool(val_ids),selection_metric=selection_metric,
        completed_trials=sum(r['completed_trials'] for r in state.get('event_study_effort',{}).values()),
        completed_trial_solves=sum(r['completed_trial_solves'] for r in state.get('event_study_effort',{}).values()),
        completed_optimizer_wall_s=sum(r['completed_optimizer_wall_s'] for r in state.get('event_study_effort',{}).values()),
        cumulative_wall_s=state['cumulative_wall_s'],test_evaluated=False,
        sensitivity=dict(probes=config['evaluation']['sensitivity_probes'],significant_voxels=int(np.count_nonzero(diagonal>threshold)),
                         regularization_excluded=True,estimator='Hutchinson diagonal J_data.T J_data; may be noisy with few probes'),
        resume_policy='Completed trials and selected-event checkpoints retained. Interrupted inner optimizations restart from the same frozen event base; SciPy inverse-Hessian history is not serialized.'))
    export_model(folder/'selected_model.hd5',grid,best_a)
    return best_a,decode(best_state['selected'])
