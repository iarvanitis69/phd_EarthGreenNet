"""Nested synthetic P-arrival experiment on actual preprocessing geometries.

Separate research driver: production inversion, inputs and archived checkpoints
are never edited. Ray parameters, averaging, physical bounds and oscillation
retries follow the earlier synthetic experiment. Locks exist ONLY in a revisit
transaction. New-event transactions can update every traversed cell normally.
"""
from __future__ import annotations

import argparse
from collections import defaultdict, deque, OrderedDict
from copy import deepcopy, copy
from dataclasses import replace
from datetime import datetime
import hashlib
import html
import json
import logging
from math import fsum
from pathlib import Path
import pickle
import random
import time

import h5py
import numpy as np
import optuna
from scipy.special import expit
import yaml

from eikonal_inversion.data import document
from inspect_preprocessing_overlap import DEFAULT, rank_training
from incremental_eikonal_inversion.data import Hypothesis, Event
from incremental_eikonal_inversion.engine import candidate, GeometryNotSettled
from incremental_eikonal_inversion.rays import extract
from incremental_eikonal_inversion.search import bounds, narrowed, suggest
from incremental_eikonal_inversion.state import ModelState, Transaction, Ray
from incremental_eikonal_inversion.verification import code_id
from new_idea_eikonal.model.grid import load_model
from new_idea_eikonal.data.origins import read_origins
from new_idea_eikonal.spacetime.stopping import TrialStopping
from reprocess_fixed_shared_synthetic import region_error, sha
from retry_oscillatory_spacetime import BETAS, contract, hypothesis_dict
from synthetic_fast_forward import FastEikonal, verify_equivalence, CachedRayTracing, verify_rays
from eikonal_observability import ObservedSolver, TrialLogger, IterationArchive

ROOT=Path(__file__).resolve().parent
OLD_CONFIG=ROOT/'incremental_eikonal_inversion/outputs/2026_12_06_12_23_02_SPACETIME_RETRY/configuration.yaml'
SIZES=(2,5,10,20,50,100)


def atomic_json(path: Path,value: dict) -> None:
    temp=path.with_suffix('.tmp.json');temp.write_text(json.dumps(value,indent=2));temp.replace(path)


class RevisitTransaction(Transaction):
    """Immutable locks for this search only; no extra votes or damping."""
    def replace_ray(self,ray):
        super().replace_ray(ray)
        self.execution_revision=getattr(self,'execution_revision',0)+1

    def raw_values(self,cells):
        cells=np.asarray(cells,dtype=int)
        data,counts=super().raw_values(cells)
        for j,c in enumerate(cells):
            if self.base.lock_mask.flat[c] or int(c) not in self.cells:
                data[j]=self.base.a.flat[c]
        return data,counts

    def overlay_components(self,cells):
        data,counts=self.raw_values(cells)
        return data,np.zeros(len(data)),data,counts

    def commit(self):
        raise RuntimeError('Use explicit research-state acceptance after completed search')


class ResearchState(ModelState):
    """Raw active averages are distinct from temporarily constrained physical a."""
    def __init__(self,grid,config,rays=None,hypotheses=None,effective=None,version=0):
        super().__init__(grid,config)
        self.lock_mask=np.zeros(grid.shape,dtype=bool)
        self.rays={rid:r.copied() for rid,r in (rays or {}).items()}
        self.hypotheses={eid:h.copied() for eid,h in (hypotheses or {}).items()}
        self.version=version
        for rid,ray in self.rays.items():
            for c,length in ray.lengths.items():
                self.voxel_rays.setdefault(c,{})[rid]=ray.contribution
                self.voxel_lengths.setdefault(c,{})[rid]=length
        for c,votes in self.voxel_rays.items():
            self.N.flat[c]=len(votes);self.A.flat[c]=fsum(votes.values())
            self.W.flat[c]=fsum(self.voxel_lengths[c].values())
            self.a_data.flat[c]=self.A.flat[c]/self.N.flat[c];self.ever_traversed.flat[c]=True
        self.a=self.a_data.copy() if effective is None else np.asarray(effective).copy()
        self.validate()

    def transaction(self):
        return RevisitTransaction(self)

    def view(self,event_id=None):
        """Only a revisit locks cells shared with another event at its start."""
        view=copy(self);view.lock_mask=np.zeros(self.grid.shape,dtype=bool)
        if event_id is not None:
            for c,votes in self.voxel_rays.items():
                eids={eid for eid,_ in votes}
                if event_id in eids and len(eids)>1:view.lock_mask.flat[c]=True
        view.lock_mask.setflags(write=False)
        return view

    def accept(self,result,config,eid):
        tx=result.transaction;ids=np.arange(self.a.size)
        effective=tx.overlay_a(ids).reshape(self.grid.shape)
        np.testing.assert_array_equal(effective[tx.base.lock_mask],self.a[tx.base.lock_mask])
        rays=dict(self.rays);rays.update(tx.rays)
        hypotheses=dict(self.hypotheses);hypotheses[eid]=result.hypothesis.copied()
        return ResearchState(self.grid,config,rays,hypotheses,effective,self.version+1)

    def validate(self):
        rebuilt=defaultdict(dict)
        for rid,ray in self.rays.items():
            assert rid==ray.id
            for c in ray.lengths:rebuilt[c][rid]=ray.contribution
        assert dict(rebuilt)==self.voxel_rays
        for c in range(self.a.size):
            votes=rebuilt.get(c,{})
            assert self.N.flat[c]==len(votes)
            assert abs(self.A.flat[c]-fsum(votes.values()))<1e-12
            mean=fsum(votes.values())/len(votes) if votes else 0.
            assert abs(self.a_data.flat[c]-mean)<1e-12
        assert np.isfinite(self.a).all()


def fingerprint(state):
    return hashlib.sha256(state.a.tobytes()+state.a_data.tobytes()+state.N.tobytes()+state.A.tobytes()+state.W.tobytes()+
        json.dumps(sorted((rid,float(r.contribution),sorted((int(c),float(l)) for c,l in r.lengths.items()))
                          for rid,r in state.rays.items()),sort_keys=True).encode()+
        json.dumps({e:hypothesis_dict(h) for e,h in state.hypotheses.items()},sort_keys=True).encode()).hexdigest()


def make_dataset(config,folder):
    """Generate synthetic arrivals; real P times never enter the objective."""
    preprocessing=Path(config['preprocessing']);order,audit,event_voxels=rank_training(preprocessing)
    grid=load_model(preprocessing,dict(config,velocity_bounds=[.8,1.2]))
    grid=replace(grid,minimum=.8*grid.reference,maximum=1.2*grid.reference)
    atomic_json(folder/'forward_verification.json',verify_equivalence(grid,config['solver'],samples=3))
    solver=FastEikonal(grid,config['solver'])
    # Define the anomaly before looking at any inversion result.
    common=set(event_voxels[order[0]])&set(event_voxels[order[1]])
    xyz=np.asarray([grid.centers[tuple(map(int,c.split(',')))] for c in sorted(common)])
    center=xyz.mean(0);scale=2*grid.spacing
    true_a=-.7*np.exp(-np.sum(((grid.centers-center)/scale)**2,axis=-1))
    truth=grid.minimum+(grid.maximum-grid.minimum)*expit(true_a)
    events=[];true_h={};true_cells={};event_counts=np.zeros(grid.shape,dtype=np.int64)
    with h5py.File(preprocessing/'boundaries.hd5','r') as h:
        records=h['collections/boundaries/events/included']
        for index,eid in enumerate(order):
            group=records[eid];d=document(group['event.json']);payload=d['data']['included']
            source=np.asarray(payload['cart'],dtype=float);station_records={}
            if not grid.contains(source):raise ValueError(f'Invalid source {eid}')
            for name,ds in group.items():
                if name=='event.json':continue
                doc=document(ds)
                if doc.get('type')!='station':continue
                v=doc['data']['included'];sid=doc.get('station',v.get('station'))
                pick=v.get('station_p_arrival',{})
                if pick.get('reliable') is not True:continue
                if not str(pick.get('phase_hint',pick.get('phase','P'))).upper().startswith('P'):continue
                receiver=np.asarray(v['cart'],dtype=float)
                if not grid.contains(receiver):continue
                if sid in station_records and not np.array_equal(receiver,station_records[sid]):
                    raise ValueError(f'Conflicting station coordinates: {eid}/{sid}')
                station_records[sid]=receiver
            stations=tuple(sorted(station_records));receivers=np.asarray([station_records[s] for s in stations])
            if len(stations)<2:raise ValueError(f'Fewer than two reliable P stations in selected event {eid}')
            # The true source uses the real geometry. The known catalog offset
            # matches the old synthetic fixture, explicitly recorded in YAML.
            offset=np.array([.015,.010,.010]);initial=source+offset
            if not grid.contains(initial):raise ValueError('Synthetic initial offset leaves grid')
            hy=Hypothesis(source,0.);field=solver.solve(truth,source)
            observed=solver.sample(field,receivers)
            event=Event(eid,stations,receivers,observed,np.ones(len(stations)),Hypothesis(initial,.010),
                'synthetic seconds relative to stored event origin',
                dict(source='preprocessing boundaries geometry; synthetic noiseless P arrivals',
                     original_event_document=payload))
            rays=extract(solver,field,event,hy,{s:0. for s in stations},config['rays'])
            cells=set().union(*(set(r.lengths) for r in rays));true_cells[eid]=sorted(cells)
            event_counts.ravel()[list(cells)]+=1;events.append(event);true_h[eid]=hy
            if index%10==0:logging.info('synthetic generation %d/100 stations=%d',index+1,len(stations))
    # Fixed evaluation regions: 25 cells common to the first TWO TRUE ray sets.
    shared=set(true_cells[order[0]])&set(true_cells[order[1]])
    if len(shared)<25:raise ValueError('Fewer than 25 true shared cells; explicit region decision required')
    ranked=sorted(shared,key=lambda c:(-int(event_counts.flat[c]),float(np.linalg.norm(grid.centers.reshape(-1,3)[c]-center)),c))
    primary=np.zeros(grid.shape,dtype=bool);primary.ravel()[ranked[:25]]=True
    fixed3=np.zeros(grid.shape,dtype=bool);fixed3.ravel()[ranked[:3]]=True
    audit.update(selected_events=order,grid_shape=list(grid.shape),spacing_km=grid.spacing.tolist(),
        gaussian=dict(a_amplitude=-.7,center_km=center.tolist(),length_scales_km=scale.tolist(),
            equation='a_true=-0.7*exp(-sum(((xyz-center)/scale)^2)); S_true=S_min+(S_max-S_min)*expit(a_true)'),
        evaluation_region_policy='25 first-two-event true shared cells ranked by event coverage, then distance to anomaly centre; fixed for all N',
        new_primary_25_ids=np.flatnonzero(primary).tolist(),new_first_shared_3_ids=np.flatnonzero(fixed3).tolist(),
        old_3_61_percent_comparable=False,
        note='New real-geometry synthetic experiment; new 25/3 regions, not the old miniature-grid IDs. All reliable P station geometries are used; archived spectral subset is selection guidance only.')
    atomic_json(folder/'dataset_audit.json',audit)
    with h5py.File(folder/'synthetic_inputs.hd5','w') as h:
        for key in ('centers','origin','spacing','depth','reference','minimum','maximum'):
            h.create_dataset('grid/'+key,data=getattr(grid,key))
        h.create_dataset('truth/a',data=true_a);h.create_dataset('truth/slowness',data=truth)
        h.create_dataset('regions/primary25',data=primary);h.create_dataset('regions/shared3',data=fixed3)
        for i,event in enumerate(events):
            g=h.create_group(f'events/{i:03d}');g.attrs['event_id']=event.id
            g.create_dataset('stations',data=np.asarray(event.stations,dtype=h5py.string_dtype()))
            for key in ('receivers','observed'):g.create_dataset(key,data=getattr(event,key))
            g.create_dataset('true_xyz',data=true_h[event.id].xyz);g.create_dataset('initial_xyz',data=event.reference.xyz)
            g.create_dataset('true_voxels',data=true_cells[event.id]);g.attrs['initial_t0']=event.reference.t0
    return grid,events,true_h,truth,primary,fixed3,true_cells,audit


def load_dataset(folder,config):
    from eikonal_inversion.data import Grid
    with h5py.File(folder/'synthetic_inputs.hd5','r') as h:
        grid=Grid(**{k:h['grid/'+k][:] for k in ('centers','origin','spacing','depth','reference','minimum','maximum')})
        events=[];true_h={};true_cells={}
        for g in h['events'].values():
            eid=g.attrs['event_id'];stations=tuple(g['stations'].asstr()[:])
            events.append(Event(eid,stations,g['receivers'][:],g['observed'][:],np.ones(len(stations)),
                Hypothesis(g['initial_xyz'][:],float(g.attrs['initial_t0'])),'synthetic',{'source':'saved synthetic dataset'}))
            true_h[eid]=Hypothesis(g['true_xyz'][:],0.);true_cells[eid]=g['true_voxels'][:].tolist()
        return grid,events,true_h,h['truth/slowness'][:],h['regions/primary25'][:],h['regions/shared3'][:],true_cells,json.loads((folder/'dataset_audit.json').read_text())


def raw_losses(state,events,solver):
    return {e.id:float(np.mean((state.hypotheses.get(e.id,e.reference).t0+
        solver.sample(solver.solve(state,state.hypotheses.get(e.id,e.reference).xyz),e.receivers)-e.observed)**2)) for e in events}


def optimize(state,event,by_id,solver,config,folder,revisit,*,iteration=None,archive=None):
    """Same TPE budgets and chronological beta rescue, with all-event loss."""
    folder.mkdir(parents=True,exist_ok=True);identity=fingerprint(state)
    previous=state.hypotheses.get(event.id,event.reference)
    params={s:state.rays[event.id,s].contribution if (event.id,s) in state.rays else 0. for s in event.stations}
    original=bounds(solver,event,config);region=narrowed(original,previous,config,state.grid) if revisit else original
    # Generalize the old two-event SUM to an equal-event SUM at every N.
    local_config=deepcopy(config);local_config['processing']['affected_events_weight']=max(1,len(state.hypotheses)-1)
    maximum=config['search']['local_trials'] if revisit else config['search']['trials']
    baseline=sum(raw_losses(state,[by_id[eid] for eid in state.hypotheses],solver).values())
    observer=(TrialLogger(folder,event,state,solver,config,iteration,baseline,
              archive.cycle_before(event.id,state.hypotheses) if archive else {}) if iteration is not None else None)
    best=None;best_score=baseline;rows=[];retry_rows=[]
    evaluation_cache=OrderedDict();cache_hits=0
    study=optuna.create_study(sampler=optuna.samplers.TPESampler(seed=config['seed'],n_startup_trials=config['search']['startup_trials']),direction='minimize')
    warm=dict(zip(('X','Y','Z'),map(float,previous.xyz)));warm['t0']=previous.t0
    warm.update({f'a_{j}':params[s] for j,s in enumerate(event.stations)});study.enqueue_trial(warm)
    if revisit:
        tau=solver.sample(solver.solve(state,previous.xyz),event.receivers)
        corrected=dict(warm);corrected['t0']=float(np.clip(np.mean(event.observed-tau),region.time_lower,region.time_upper))
        if corrected['t0']!=warm['t0']:study.enqueue_trial(corrected)
    stop=TrialStopping(maximum,1,config['search']['local_no_improvement_patience'] if revisit else config['search']['no_improvement_patience'],
                       config['search']['minimum_relative_loss_improvement'],target_loss=config['search']['target_mse_s2'])
    started=time.perf_counter();feasible={}

    def evaluate(h,p):
        nonlocal cache_hits
        key=(h.xyz.tobytes(),float(h.t0).hex(),tuple(float(p[s]) for s in event.stations))
        if key in evaluation_cache:
            cache_hits+=1;evaluation_cache.move_to_end(key)
            row,result,detail=evaluation_cache[key]
            return deepcopy(row),result,detail
        rejection=None
        if observer:solver.begin(h,event)
        try:
            result=candidate(state,event,h,p,by_id,solver,local_config)
            assert abs(result.score-sum(result.losses.values()))<1e-10
            np.testing.assert_array_equal(result.transaction.overlay_a(np.arange(state.a.size))[state.lock_mask.ravel()],state.a[state.lock_mask])
            row=dict(stable=True,score=result.score,geometry_passes=result.geometry_passes,convergence_state='converged')
        except GeometryNotSettled as exc:
            result=None;d=exc.diagnostics
            rejection=d
            row={k:d.get(k) for k in ('score','geometry_passes','convergence_state','cycle_length','max_abs_delta_a','l2_delta_a')}
            row['stable']=False
        finally:
            if observer:solver.end()
        row.update(spacetime=hypothesis_dict(h),parameters=p)
        detail=observer.detail(h,p,result=result,diagnostics=rejection) if observer else None
        evaluation_cache[key]=(deepcopy(row),result,detail)
        if len(evaluation_cache)>128:evaluation_cache.popitem(last=False)
        return row,result,detail

    def rescue(bad_h,bad_params,number):
        nonlocal best,best_score
        anchor=best.hypothesis if best else previous;anchor_params=best.parameters if best else params
        reference=best_score
        for beta in BETAS:
            h=contract(anchor,bad_h,beta)
            if not original.contains(h) or not region.contains(h):raise ValueError('Beta left original bounds')
            sub=optuna.create_study(sampler=optuna.samplers.TPESampler(seed=config['seed'],n_startup_trials=config['search']['startup_trials']),direction='minimize')
            queued=set()
            for p in (bad_params,anchor_params):
                key=tuple(p[s] for s in event.stations)
                if key not in queued:sub.enqueue_trial({f'a_{j}':p[s] for j,s in enumerate(event.stations)});queued.add(key)
            substop=TrialStopping(config['search']['local_trials'],1,config['search']['local_no_improvement_patience'],config['search']['minimum_relative_loss_improvement'],target_loss=config['search']['target_mse_s2'])
            cycles=0;selected=None
            def subobjective(t):
                nonlocal cycles,selected
                lo,hi=config['search']['ray_a_bounds'];p={s:t.suggest_float(f'a_{j}',lo,hi) for j,s in enumerate(event.stations)}
                began=time.perf_counter();row,result,detail=evaluate(h,p)
                if observer:observer.emit(detail,h,p,row['score'],result is not None,t.number,phase='beta_retry',
                    parent=number,beta=beta,elapsed=time.perf_counter()-began,diagnostics=row)
                row.update(parent=number,beta=beta,subtrial=t.number);retry_rows.append(row)
                if result is None:
                    cycles+=int(row['convergence_state']=='cycle');raise optuna.TrialPruned(row['convergence_state'])
                if result.score<reference and (selected is None or result.score<selected.score):selected=result
                return result.score
            def subcallback(s,t):
                atomic_json(folder/'retry_progress.json',dict(parent=number,beta=beta,attempts=t.number+1,
                    total_extra=len(retry_rows),cycles=cycles,best_score=best_score))
                if t.state==optuna.trial.TrialState.COMPLETE:
                    substop.observe(t.value)
                    if t.value<reference:s.stop();return
                if substop.reason is not None:s.stop()
            sub.optimize(subobjective,n_trials=config['search']['local_trials'],callbacks=[subcallback])
            if selected is not None:
                best=selected;best_score=selected.score;return selected
            if cycles==0:break
        return None

    def objective(t):
        nonlocal best,best_score
        h=suggest(t,region);lo,hi=config['search']['ray_a_bounds']
        p={s:t.suggest_float(f'a_{j}',lo,hi) for j,s in enumerate(event.stations)}
        began=time.perf_counter();row,result,detail=evaluate(h,p)
        if observer:observer.emit(detail,h,p,row['score'],result is not None,t.number,
            elapsed=time.perf_counter()-began,diagnostics=row)
        row['trial']=t.number;rows.append(row)
        if result is not None:
            feasible[t.number]=result.score
            if result.score<best_score or (best is None and result.score<=baseline+1e-14):best=result;best_score=result.score
            return result.score
        if row['convergence_state']=='cycle':
            result=rescue(h,p,t.number)
            if result is not None:feasible[t.number]=result.score
        raise optuna.TrialPruned(row['convergence_state'])

    def callback(s,t):
        if t.number in feasible:stop.observe(feasible[t.number])
        atomic_json(folder/'progress.json',dict(primary=len(rows),extra=len(retry_rows),best_score=best_score,baseline=baseline))
        if stop.reason is not None:s.stop()

    study.optimize(objective,n_trials=maximum,callbacks=[callback])
    assert fingerprint(state)==identity
    report=dict(event=event.id,revisit=revisit,baseline=baseline,best_score=best_score,
        locked_voxels=int(state.lock_mask.sum()),primary=rows,retries=retry_rows,wall_s=time.perf_counter()-started,
        exact_evaluation_cache_hits=cache_hits,
        accepted=best is not None,stop_reason=stop.reason or 'attempt_budget',
        best=dict(spacetime=hypothesis_dict(best.hypothesis),parameters=best.parameters,score=best.score) if best else None)
    atomic_json(folder/'report.json',report)
    return best,report


def coverage(rays,shape):
    """Count distinct events, not station rays, in each cell."""
    cells=defaultdict(set)
    for r in rays.values():
        for c in r.lengths:cells[c].add(r.event_id)
    out=np.zeros(shape,dtype=np.int64)
    for c,events in cells.items():out.flat[c]=len(events)
    return out


def assessment(state,events,true_h,truth,primary,shared3,true_cells,solver):
    count=np.zeros(state.grid.shape,dtype=np.int64)
    for e in events:count.ravel()[true_cells[e.id]]+=1
    masks=dict(primary25=primary,first_shared3=shared3,all_true_rays=count>0)
    slow=state.slowness
    errors={k:dict(initial=region_error(state.grid.reference,truth,m),estimated=region_error(slow,truth,m)) for k,m in masks.items()}
    ls=raw_losses(state,events,solver);obs=sum(len(e.stations) for e in events)
    rows=[]
    for e in events:
        h=state.hypotheses.get(e.id,e.reference)
        rows.append(dict(event=e.id,stations=len(e.stations),mse=ls[e.id],
            hypocenter_error_m=float(1000*np.linalg.norm(h.xyz-true_h[e.id].xyz)),
            origin_error_ms=float(1000*abs(h.t0-true_h[e.id].t0))))
    return dict(events=len(events),observations=obs,regions=errors,arrival_mse=float(np.mean(list(ls.values()))),
        arrival_rmse_ms=float(1000*np.sqrt(np.mean(list(ls.values())))),event_metrics=rows,
        true_events_per_voxel=count.tolist(),estimated_events_per_voxel=coverage(state.rays,state.grid.shape).tolist(),
        assimilated_events=len({e for e,_ in state.rays}),
        true_shared_voxels=int((count>1).sum()),true_union_voxels=int((count>0).sum()))


def save_checkpoint(path,state,meta,truth):
    temp=path.with_suffix('.tmp.hd5')
    with h5py.File(temp,'w') as h:
        h.attrs['metadata']=json.dumps(meta);h.attrs['schema']='synthetic_event_count_temporary_locks_v1'
        h.attrs['version']=state.version
        h.attrs['event_order']=json.dumps(list(state.hypotheses))
        h.attrs['ray_order']=json.dumps([list(rid) for rid in state.rays])
        for k in ('a','a_data','N','A','W'):h.create_dataset('model/'+k,data=getattr(state,k))
        h.create_dataset('model/slowness',data=state.slowness);h.create_dataset('model/truth',data=truth)
        for i,ray in enumerate(state.rays.values()):
            g=h.create_group('rays/'+str(i));g.attrs.update(event=ray.event_id,station=ray.station_id,contribution=ray.contribution)
            g.create_dataset('path',data=ray.path);g.create_dataset('cells',data=list(ray.lengths));g.create_dataset('lengths',data=list(ray.lengths.values()))
        for eid,hy in state.hypotheses.items():
            g=h.create_group('hypotheses/'+eid);g.attrs['t0']=hy.t0;g.create_dataset('xyz',data=hy.xyz)
    temp.replace(path)


def restore(path,grid,config):
    with h5py.File(path,'r') as h:
        rays={}
        ray_group=h.get('rays',{})
        for key in sorted(ray_group,key=int):
            g=ray_group[key]
            r=Ray(g.attrs['event'],g.attrs['station'],float(g.attrs['contribution']),g['path'][:],
                dict(zip(map(int,g['cells'][:]),map(float,g['lengths'][:]))),0.,0.)
            rays[r.id]=r
        hypotheses={eid:Hypothesis(g['xyz'][:],float(g.attrs['t0'])) for eid,g in h.get('hypotheses',{}).items()}
        if 'event_order' in h.attrs:
            order=json.loads(h.attrs['event_order'])
            if set(order)!=set(hypotheses) or len(order)!=len(hypotheses):raise ValueError('Corrupt event order')
            hypotheses={eid:hypotheses[eid] for eid in order}
        if 'ray_order' in h.attrs:
            order=[tuple(rid) for rid in json.loads(h.attrs['ray_order'])]
            if set(order)!=set(rays) or len(order)!=len(rays):raise ValueError('Corrupt ray order')
            rays={rid:rays[rid] for rid in order}
        state=ResearchState(grid,config,rays,hypotheses,h['model/a'][:],int(h.attrs['version']))
        for k in ('N','A','W','a_data'):np.testing.assert_allclose(getattr(state,k),h['model/'+k][:],rtol=0,atol=1e-12)
        metadata=json.loads(h.attrs['metadata'])
        if 'outer_oscillation' in h.attrs and metadata.get('history'):
            metadata['history'][-1]['outer_oscillation']=json.loads(h.attrs['outer_oscillation'])
        if 'rng' in h:
            random.setstate(pickle.loads(h['rng/python'][:].tobytes()))
            np.random.set_state(pickle.loads(h['rng/numpy'][:].tobytes()))
        return state,metadata


def report_html(meta,folder):
    body=['<!doctype html><html lang="el"><meta charset="utf-8"><title>Συνθετικό πείραμα αριθμού events</title>',
        '<style>body{font:16px/1.5 system-ui;max-width:1200px;margin:30px auto}table{border-collapse:collapse}td,th{padding:9px;border:1px solid #bbb}</style>',
        '<h1>Συνθετικές αφίξεις με πραγματικές γεωμετρίες</h1>',
        '<p>Νέο πλέγμα και νέο Gaussian πεδίο γύρω από το μοντέλο Βαλιανάτου. Το παλιό 3,61% δεν είναι συγκρίσιμη βάση. Κοινά, διαδοχικά υποσύνολα 100 training events. Χωρίς χωρική εξομάλυνση. Προσωρινό κλείδωμα μόνο μέσα σε επανεπεξεργασία· νέα events ενημερώνουν τα κοινά voxels μέσω του αριθμητικού μέσου.</p>',
        '<p>Το σφάλμα είναι 100 ‖S_est−S_true‖₂/‖S_true‖₂ στην αντίστοιχη περιοχή. Τα ίδια νέα 25 voxels και τα ίδια νέα 3 κοινά voxels χρησιμοποιούνται σε όλα τα N. Οι αληθινές τιμές χρησιμοποιούνται μόνο για δημιουργία/αξιολόγηση συνθετικών δεδομένων.</p>',
        '<p>Κατάσταση: '+html.escape(meta['status'])+'</p>',
        '<table><tr><th>Events</th><th>Αρχικό S στα 25 %</th><th>Τελικό S στα 25 %</th><th>S σε όλες τις αληθινές ακτίνες %</th><th>S στα 3 %</th><th>RMSE ms</th><th>Εκκρεμότητες</th></tr>']
    for n in SIZES:
        x=meta['milestones'].get(str(n))
        if x:
            r=x['regions'];vals=[n,r['primary25']['initial']['relative_error_percent'],r['primary25']['estimated']['relative_error_percent'],
                r['all_true_rays']['estimated']['relative_error_percent'],r['first_shared3']['estimated']['relative_error_percent'],x['arrival_rmse_ms'],len(x['unresolved'])]
        else:vals=[n,'—','—','—','—','—','προς υπολογισμό']
        body.append('<tr>'+''.join('<td>'+html.escape(f'{v:.5g}' if isinstance(v,float) else str(v))+'</td>' for v in vals)+'</tr>')
    body.append('</table><p><a href="report.json">Αναλυτικά αποτελέσματα</a> · <a href="dataset_audit.json">Επιλογή γεωμετρίας και αληθινό πεδίο</a></p></html>')
    (folder/'report.html').write_text('\n'.join(body))


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--preprocessing',type=Path,default=DEFAULT);p.add_argument('--output',type=Path)
    p.add_argument('--resume',type=Path);p.add_argument('--prepare-only',action='store_true')
    p.add_argument('--max-events',type=int,default=100)
    args=p.parse_args(argv)
    folder=args.resume or args.output or ROOT/'incremental_eikonal_inversion/outputs'/datetime.now().strftime('%Y_%m_%d_%H_%M_%S_EVENT_COUNT_REAL_GEOMETRY')
    folder.mkdir(parents=True,exist_ok=True)
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(levelname)s %(message)s',
        handlers=[logging.FileHandler(folder/'experiment.log'),logging.StreamHandler()],force=True)
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    if args.resume:config=yaml.safe_load((folder/'configuration.yaml').read_text())
    else:
        config=yaml.safe_load(OLD_CONFIG.read_text());config['preprocessing']=str(args.preprocessing.resolve())
        config['spatial_smoothing'].update(enabled=False,**{'lambda':0.})
        config['event_count_experiment']=dict(geometry='preprocessing training only',sizes=list(SIZES),temporary_locks=True,
            objective='equal-event sum of P-arrival MSE',noise_s=0.,initial_xyz_offset_km=[.015,.010,.010],initial_t0_offset_s=.010,
            beta=list(BETAS),retry_stop='same first stable strict improvement as historical synthetic control')
        config['config_id']=hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()
        (folder/'configuration.yaml').write_text(yaml.safe_dump(config,sort_keys=False))
    if (folder/'synthetic_inputs.hd5').exists():data=load_dataset(folder,config)
    else:data=make_dataset(config,folder)
    grid,events,true_h,truth,primary,shared3,true_cells,audit=data
    if args.prepare_only:print(folder);return 0
    origins,origin_audit=read_origins(Path(config['preprocessing']),config['origin_consistency'],{e.id for e in events})
    for event in events:
        np.testing.assert_array_equal(true_h[event.id].xyz,origins[event.id][0])
    atomic_json(folder/'origin_consistency_audit.json',origin_audit)
    execution_hash=hashlib.sha256(Path(__file__).with_name('synthetic_fmm_reference.cpp').read_bytes()+
        Path(__file__).with_name('synthetic_fast_forward.py').read_bytes()).hexdigest()
    vpath=folder/'forward_verification.json'
    previous_verification=json.loads(vpath.read_text()) if vpath.exists() else {}
    if previous_verification.get('execution_hash')!=execution_hash:
        verification=verify_equivalence(grid,config['solver'],samples=3)
        verification['execution_hash']=execution_hash;atomic_json(vpath,verification)
    ray_verification=verify_rays(FastEikonal(grid,config['solver']),events[:5],truth,config['rays'])
    ray_verification['execution_hash']=execution_hash;atomic_json(folder/'ray_execution_verification.json',ray_verification)
    # Execution-only memoization. Geometry is keyed by the EXACT solved field
    # and receivers, never reused after a source/slowness change.
    import incremental_eikonal_inversion.engine as engine_module
    geometry_cache=CachedRayTracing(compiled=True);engine_module.extract=geometry_cache
    by_id={e.id:e for e in events};solver=ObservedSolver(FastEikonal(grid,config['solver']));path=folder/'checkpoint.hd5';core=code_id()
    archive=IterationArchive(folder,config)
    if path.exists():state,meta=restore(path,grid,config)
    else:
        state=ResearchState(grid,config);meta=dict(status='running',next_event=0,queue=[],reprocessings={},
            unresolved=[],history=[],milestones={},phase='new',wall_s=0.,core_code_id=core)
    if archive.index['iterations']:
        newest=archive.index['iterations'][-1]
        if newest['iteration']>len(meta['history']):
            state,meta=restore(archive.root/newest['file'],grid,config)
            logging.info('Recovered completed external iteration %d from its immutable archive',newest['iteration'])
    if meta['core_code_id']!=core:raise ValueError('Production numerical code changed during experiment')
    meta.pop('inflight_event',None)
    meta['execution_resources']=dict(field_cache_entries=solver.settings['cache_entries'],geometry_cache_entries=128,
        compiled_forward_and_curved_ray_loops=True,execution_hash=execution_hash,
        original_search_and_numerical_tolerances=True)
    start=time.perf_counter();limit=min(args.max_events,len(events))

    def record_milestone():
        n=meta['next_event']
        if meta['queue'] or n not in SIZES or str(n) in meta['milestones']:return
        measure=assessment(state,events[:n],true_h,truth,primary,shared3,true_cells,solver)
        measure.update(unresolved=list(meta['unresolved']),status='complete_with_unresolved' if meta['unresolved'] else 'settled_under_search_budget')
        meta['milestones'][str(n)]=measure
        save_checkpoint(folder/f'result_{n:03d}_events.hd5',state,dict(events=n,assessment=measure),truth)
        logging.info('MILESTONE N=%d S25=%.6f%% initial=%.6f%% RMSE=%.6fms unresolved=%d',n,
            measure['regions']['primary25']['estimated']['relative_error_percent'],measure['regions']['primary25']['initial']['relative_error_percent'],measure['arrival_rmse_ms'],len(meta['unresolved']))

    while meta['next_event']<limit or meta['queue']:
        revisit=bool(meta['queue'])
        if revisit:
            eid=meta['queue'].pop(0);event=by_id[eid]
            used=meta['reprocessings'].get(eid,0)
            if used>=config['processing']['max_reprocessings_per_event']:
                if eid not in meta['unresolved']:meta['unresolved'].append(eid)
                # The last queued item may hit its budget exactly at N=100.
                # Record that measured endpoint before the loop can terminate.
                record_milestone()
                save_checkpoint(path,state,meta,truth);atomic_json(folder/'report.json',meta);report_html(meta,folder)
                continue
            meta['reprocessings'][eid]=used+1
        else:
            event=events[meta['next_event']];eid=event.id
            # Each introduction has its own existing bounded affected queue.
            meta['reprocessings']={};meta['queue_steps']=0
            state.hypotheses[eid]=event.reference.copied()
        active=[e for e in events[:meta['next_event']+int(not revisit)]]
        if revisit:active=[by_id[e] for e in state.hypotheses]
        old_times={e.id:solver.sample(solver.solve(state,state.hypotheses[e.id].xyz),e.receivers) for e in active}
        view=state.view(eid if revisit else None);before_a=state.a.copy()
        logging.info('events=%d task=%d event=%s revisit=%s locked=%d queue=%d',len(active),len(meta['history']),eid,revisit,int(view.lock_mask.sum()),len(meta['queue']))
        target=folder/'searches'/f'{len(meta["history"]):05d}_{datetime.now().strftime("%H%M%S_%f")}'
        # Preserve the frozen pre-search state too. A killed first search never
        # loses input selection or completed work. In-flight ray votes are absent.
        saved=deepcopy(meta)
        if revisit:
            saved['queue']=[eid]+saved['queue'];saved['reprocessings'][eid]-=1
        saved['inflight_event']=eid
        save_checkpoint(path,state,saved,truth)
        best,details=optimize(view,event,by_id,solver,config,target,revisit,
                             iteration=len(meta['history'])+1,archive=archive)
        changed=[];affected=[]
        if best is not None:
            state=state.accept(best,config,eid)
            committed_score=sum(raw_losses(state,active,solver).values())
            np.testing.assert_allclose(committed_score,best.score,rtol=0,atol=1e-10)
            if committed_score>details['baseline']+1e-10:
                raise RuntimeError('Committed updated field increased the common loss')
            changed=np.flatnonzero(abs(state.a-before_a)>1e-12).tolist()
            changed_set=set(changed)
            for other in active:
                if other.id==eid:continue
                h=state.hypotheses[other.id]
                tau=solver.sample(solver.solve(state,h.xyz),other.receivers)
                intersects=any(changed_set&set(state.rays[other.id,s].lengths) for s in other.stations if (other.id,s) in state.rays)
                if intersects or np.max(abs(tau-old_times[other.id]))>config['solver']['update_tolerance_s']:
                    affected.append(other.id)
            for other in affected:
                if other not in meta['queue']:meta['queue'].append(other)
            if eid in meta['unresolved']:meta['unresolved'].remove(eid)
        elif eid not in meta['unresolved']:meta['unresolved'].append(eid)
        if not revisit:meta['next_event']+=1
        else:meta['queue_steps']=meta.get('queue_steps',0)+1
        if meta.get('queue_steps',0)>=config['processing']['max_queue_steps_per_event']:
            meta['unresolved']=sorted(set(meta['unresolved'])|set(meta['queue']));meta['queue']=[]
        meta['history'].append(dict(event=eid,revisit=revisit,accepted=best is not None,locked=int(view.lock_mask.sum()),
            changed_voxels=len(changed),affected=affected,primary=len(details['primary']),extra=len(details['retries']),
            cycles=sum(x['convergence_state']=='cycle' for x in details['primary']+details['retries']),
            score=details['best_score'],wall_s=details['wall_s'],report=str(target/'report.json')))
        record_milestone()
        completed_loss=sum(raw_losses(state,active,solver).values())
        meta['history'][-1]['outer_oscillation']=archive.finish(state,event,meta,solver,save_checkpoint,truth,completed_loss)
        meta['wall_s']+=time.perf_counter()-start;start=time.perf_counter()
        save_checkpoint(path,state,meta,truth);atomic_json(folder/'report.json',meta);report_html(meta,folder)
    meta['status']='complete_with_unresolved' if meta['unresolved'] else 'complete'
    if limit<100:meta['status']='partial_requested_limit'
    meta['production_code_unchanged']=code_id()==core
    meta['geometry_cache']=dict(hits=geometry_cache.hits,misses=geometry_cache.misses)
    assert meta['production_code_unchanged']
    save_checkpoint(path,state,meta,truth);atomic_json(folder/'report.json',meta);report_html(meta,folder)
    print(folder/'report.html',flush=True)
    return 0


if __name__=='__main__':raise SystemExit(main())
