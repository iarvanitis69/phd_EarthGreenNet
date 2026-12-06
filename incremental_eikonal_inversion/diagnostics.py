"""Explicit denominators for unstable trials, unsolved events and touched voxels."""
from __future__ import annotations

import csv
import json
from pathlib import Path
import numpy as np
import optuna
import h5py


def distribution(values) -> dict:
    if not values:
        return dict(count=0,min=None,median=None,mean=None,max=None)
    return dict(count=len(values),min=float(np.min(values)),median=float(np.median(values)),
                mean=float(np.mean(values)),max=float(np.max(values)))


def save_search(folder: Path, event_id: str, studies, *, adjust_rays: bool, grid_id: str = 'unspecified') -> dict:
    """Every COMPLETE/PRUNED/FAIL attempt is counted; WAITING is not a trial yet."""
    rows=[];affected=set();geometry=set()
    for phase,study in enumerate(studies):
        for t in study.trials:
            if t.state not in (optuna.trial.TrialState.COMPLETE,optuna.trial.TrialState.PRUNED,optuna.trial.TrialState.FAIL):
                continue
            diagnostics=t.user_attrs.get('rejection_diagnostics',{})
            affected.update(diagnostics.get('changed_slowness_voxels',[]))
            geometry.update(diagnostics.get('geometry_changed_voxels',[]))
            rows.append(dict(phase=phase,trial=t.number,state=t.state.name,
                geometry_rejected='rejection_reason' in t.user_attrs,
                reason=t.user_attrs.get('rejection_reason'),score=t.value,
                event_mse_s2=t.user_attrs.get('losses',{}).get(event_id),
                cycle_length=diagnostics.get('cycle_length',0),
                convergence_state=diagnostics.get('convergence_state','converged' if t.state.name=='COMPLETE' else t.state.name),
                max_abs_delta_a=diagnostics.get('max_abs_delta_a',max((r['max_abs_delta_a'] for r in t.user_attrs.get('inner_trace',[])),default=0.)),
                l2_delta_a=diagnostics.get('l2_delta_a',max((r['l2_delta_a'] for r in t.user_attrs.get('inner_trace',[])),default=0.)),
                changed_voxels=len(diagnostics.get('changed_slowness_voxels',t.user_attrs.get('changed_voxels',[]))),
                geometry_passes=t.user_attrs.get('geometry_passes',diagnostics.get('geometry_passes',0))))
    accepted=[r for r in rows if r['state']=='COMPLETE'];rejected=[r for r in rows if r['geometry_rejected']]
    report=dict(event_id=event_id,grid_id=grid_id,ray_parameters_optimized=adjust_rays,attempted_trials=len(rows),
        accepted_trials=len(accepted),geometry_rejected_trials=len(rejected),
        geometry_rejected_percent=100*len(rejected)/len(rows) if rows else None,
        denominator='all terminal trial attempts (COMPLETE + PRUNED + FAIL); WAITING/RUNNING excluded',
        no_acceptable_solution=bool(not accepted),
        unique_changed_slowness_voxels_in_rejected_trials=sorted(affected),
        unique_geometry_changed_voxels_in_rejected_trials=sorted(geometry),
        affected_voxel_count=len(affected),geometry_affected_voxel_count=len(geometry),
        accepted_scores_s2=distribution([r['score'] for r in accepted]),
        accepted_event_mse_s2=distribution([r['event_mse_s2'] for r in accepted if r['event_mse_s2'] is not None]),
        trials=rows,acceptance_means='finite objective and settled ray-vote geometry; does not imply target MSE reached')
    temp=folder/'search_diagnostics.tmp';temp.write_text(json.dumps(report,indent=2));temp.replace(folder/'search_diagnostics.json')
    with (folder/'trial_losses.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]) if rows else ['phase','trial','state','score'])
        writer.writeheader();writer.writerows(rows)
    return report


def aggregate(root: Path) -> dict:
    """Group repeated searches by event ID; report search failures separately."""
    reports=[]
    for path in root.rglob('search_diagnostics.json'):
        report=json.loads(path.read_text())
        if report['ray_parameters_optimized']:
            reports.append((path,report))
    attempted=sum(r['attempted_trials'] for _,r in reports)
    rejected=sum(r['geometry_rejected_trials'] for _,r in reports)
    events={};affected={};geometry={};accepted=[]
    for path,r in reports:
        events.setdefault(r['event_id'],[]).append(r)
        gid=r.get('grid_id','unspecified')
        affected.setdefault(gid,set()).update(r['unique_changed_slowness_voxels_in_rejected_trials'])
        geometry.setdefault(gid,set()).update(r['unique_geometry_changed_voxels_in_rejected_trials'])
        accepted.extend(row['event_mse_s2'] for row in r['trials'] if row['state']=='COMPLETE' and row['event_mse_s2'] is not None)
    failed=[eid for eid,items in events.items() if not any(r['accepted_trials'] for r in items)]
    output=dict(event_count=len(events),events_without_any_acceptable_solution=len(failed),
        events_without_any_acceptable_solution_percent=100*len(failed)/len(events) if events else None,
        failed_event_ids=failed,event_searches=len(reports),
        searches_without_acceptable_solution=sum(r['no_acceptable_solution'] for _,r in reports),
        attempted_trials=attempted,geometry_rejected_trials=rejected,
        geometry_rejected_percent=100*rejected/attempted if attempted else None,
        affected_voxels=sum(map(len,affected.values())),geometry_affected_voxels=sum(map(len,geometry.values())),
        affected_voxels_by_grid={gid:dict(count=len(ids),voxel_ids=sorted(ids),
            geometry_count=len(geometry.get(gid,set())),geometry_voxel_ids=sorted(geometry.get(gid,set())))
            for gid,ids in affected.items()},
        accepted_event_mse_s2=distribution(accepted),
        per_search=[dict(path=str(p.relative_to(root)),event_id=r['event_id'],
            attempted_trials=r['attempted_trials'],geometry_rejected_percent=r['geometry_rejected_percent'],
            affected_voxels=r['affected_voxel_count'],accepted_event_mse_s2=r['accepted_event_mse_s2'],
            no_acceptable_solution=r['no_acceptable_solution']) for p,r in reports],
        scope='only ray-parameter searches; source-only searches excluded to avoid diluting geometry-failure rates',
        voxel_union_scope='distinct (grid_id, voxel_index) pairs; never merge index numbers of different physical grids')
    (root/'diagnostics_summary.json').write_text(json.dumps(output,indent=2))
    return output


def save_update(path, state, candidate, old_rays, changed_cells):
    """Sparse reviewable geometry history, without accumulating dense time fields."""
    path=Path(path);temporary=path.with_suffix('.tmp.hd5')
    path.parent.mkdir(parents=True,exist_ok=True)
    with h5py.File(temporary,'w') as archive:
        archive.attrs.update(event_id=next(iter(candidate.transaction.hypotheses)),
                             model_version=state.version,score=candidate.score,losses=json.dumps(candidate.losses))
        archive.create_dataset('changed_voxel_ids',data=changed_cells)
        archive.create_dataset('recomputed_node_ids',data=np.flatnonzero(candidate.field.recomputed.ravel()))
        archive.attrs.update(node_shape=candidate.field.times.shape,solver_mode=candidate.field.mode,
                             fallback_reason=candidate.field.reason)
        for i,(rid,ray) in enumerate(candidate.transaction.rays.items()):
            g=archive.create_group(str(i));g.attrs.update(event_id=rid[0],station_id=rid[1],a_ray=ray.contribution,
                                                         travel_time_s=ray.travel_time,residual_s=ray.residual)
            g.create_dataset('new_path',data=ray.path)
            old=old_rays.get(rid)
            if old is not None:
                g.create_dataset('old_path',data=old.path)
            for name,ids in candidate.transaction.deltas[rid].items():
                g.create_dataset(name+'_voxels',data=sorted(ids),dtype=np.int64)
            changed=candidate.transaction.length_changes.get(rid,{})
            ids=sorted(changed)
            g.create_dataset('retained_length_changed_voxels',data=ids,dtype=np.int64)
            g.create_dataset('retained_old_lengths_km',data=[changed[i][0] for i in ids])
            g.create_dataset('retained_new_lengths_km',data=[changed[i][1] for i in ids])
    temporary.replace(path)
