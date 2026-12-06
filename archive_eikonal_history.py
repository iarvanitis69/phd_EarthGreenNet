"""Reconstruct completed synthetic states from selected solutions, never Optuna.

Every replayed solution is certified by the existing ray-vote fixed point and
the archived objective. The final arrays must match the saved live checkpoint
before any historical archives are written. Original checkpoints are read-only.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from pathlib import Path
import json
import numpy as np
import yaml
from synthetic_event_count import ResearchState,load_dataset,restore,save_checkpoint,raw_losses,ROOT
from synthetic_fast_forward import FastEikonal,CachedRayTracing
from incremental_eikonal_inversion.data import Hypothesis
from incremental_eikonal_inversion.engine import candidate
import incremental_eikonal_inversion.engine as engine
from eikonal_observability import IterationArchive,atomic_json


def replay(folder: Path,write=False):
    if write:
        replay(folder,False)
    config=yaml.safe_load((folder/'configuration.yaml').read_text())
    grid,events,true_h,truth,*_=load_dataset(folder,config);solver=FastEikonal(grid,config['solver'])
    engine.extract=CachedRayTracing(compiled=True)
    target,expected=restore(folder/'checkpoint.hd5',grid,config)
    state=ResearchState(grid,config);by_id={e.id:e for e in events}
    control=deepcopy(expected)
    control.update(history=[],queue=[],reprocessings={},queue_steps=0,next_event=0,unresolved=[],milestones={},wall_s=0.)
    control.pop('inflight_event',None);control['status']='running'
    control['historical_reconstruction']='selected accepted solutions replayed without parameter search; prior global RNG states were not recorded'
    archive=IterationArchive(folder,config) if write else None
    stages=[]
    for row in expected['history']:
        event=by_id[row['event']];revisit=row['revisit']
        while control['queue'] and control['reprocessings'].get(control['queue'][0],0)>=config['processing']['max_reprocessings_per_event']:
            ignored=control['queue'].pop(0)
            if ignored not in control['unresolved']:control['unresolved'].append(ignored)
        if revisit:
            if not control['queue'] or control['queue'].pop(0)!=event.id:raise ValueError('Historical affected-queue order differs')
            control['reprocessings'][event.id]=control['reprocessings'].get(event.id,0)+1
        else:
            if control['queue'] or events[control['next_event']].id!=event.id:raise ValueError('Historical event order differs')
            control['reprocessings']={};control['queue_steps']=0
            state.hypotheses[event.id]=event.reference.copied()
        view=state.view(event.id if revisit else None)
        if int(view.lock_mask.sum())!=row['locked']:raise ValueError('Historical temporary lock mask differs')
        report_path=Path(row['report'])
        if not report_path.is_absolute():report_path=ROOT/report_path
        details=json.loads(report_path.read_text())
        if row['accepted']:
            selected=details['best'];h=Hypothesis(np.asarray(selected['spacetime']['xyz']),selected['spacetime']['t0'])
            local=deepcopy(config);local['processing']['affected_events_weight']=max(1,len(state.hypotheses)-1)
            result=candidate(view,event,h,selected['parameters'],by_id,solver,local)
            np.testing.assert_allclose(result.score,selected['score'],rtol=0,atol=1e-10)
            state=state.accept(result,config,event.id)
            if event.id in control['unresolved']:control['unresolved'].remove(event.id)
            for eid in row['affected']:
                if eid not in control['queue']:control['queue'].append(eid)
        elif event.id not in control['unresolved']:control['unresolved'].append(event.id)
        if revisit:control['queue_steps']+=1
        else:control['next_event']+=1
        if control['queue_steps']>=config['processing']['max_queue_steps_per_event']:
            control['unresolved']=sorted(set(control['unresolved'])|set(control['queue']));control['queue']=[]
        control['history'].append(deepcopy(row));control['wall_s']+=row['wall_s']
        n=control['next_event']
        if not control['queue'] and str(n) in expected['milestones']:
            control['milestones'][str(n)]=deepcopy(expected['milestones'][str(n)])
        loss=sum(raw_losses(state,[by_id[eid] for eid in state.hypotheses],solver).values())
        if archive:
            archive.finish(state,event,control,solver,save_checkpoint,truth,loss,reconstructed=True)
        stages.append(dict(iteration=len(control['history']),event=event.id,accepted=row['accepted'],common_loss=loss))
    for key in ('a','a_data','N','A','W'):
        np.testing.assert_allclose(getattr(state,key),getattr(target,key),rtol=0,atol=1e-12)
    assert set(state.rays)==set(target.rays)
    for rid,ray in state.rays.items():
        assert set(ray.lengths)==set(target.rays[rid].lengths)
        np.testing.assert_allclose(ray.path,target.rays[rid].path,rtol=0,atol=1e-10)
    for eid,h in state.hypotheses.items():
        np.testing.assert_array_equal(h.xyz,target.hypotheses[eid].xyz)
        assert h.t0==target.hypotheses[eid].t0
    output=dict(passed=True,completed_iterations=len(stages),final_physical_field_and_active_contributions_match=True,
        archived=write,scope='Completed states reconstructed from selected solutions; old per-trial voxel logs cannot be recovered without replaying those trials.',stages=stages)
    atomic_json(folder/('historical_archive_verification.json' if write else 'historical_replay_verification.json'),output)
    return output


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('folder',type=Path);p.add_argument('--write',action='store_true')
    args=p.parse_args();print(json.dumps(replay(args.folder.resolve(),args.write),indent=2))
