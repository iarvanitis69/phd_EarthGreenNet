"""Lossless trial telemetry and completed-iteration archives, without solver changes.

Trial candidates are temporary. Only completed event iterations enter the outer
cycle history. Inner ray-vote failures are reported separately and never advance
the outer oscillation counter. All geometry lengths are curved-polyline lengths.
"""
from __future__ import annotations

from copy import deepcopy
from datetime import datetime
import hashlib
import gzip
from itertools import combinations
import json
from math import fsum
from pathlib import Path
import pickle
import random
import io
import shutil
import time

import h5py
import numpy as np
from scipy.special import expit

from incremental_eikonal_inversion.state import Transaction, ModelState


def atomic_json(path, value):
    path=Path(path);temp=path.with_suffix('.tmp.json')
    temp.write_text(json.dumps(value,ensure_ascii=False,allow_nan=False,indent=2));temp.replace(path)


def physical_a(model):
    if isinstance(model,Transaction):
        return model.overlay_a(np.arange(model.base.a.size)).reshape(model.base.a.shape).copy()
    if isinstance(model,ModelState):return model.a.copy()
    raise TypeError('Trial capture requires a physical model or a transaction')


class ObservedSolver:
    """Delegating capture proxy: forwards identical arguments to the real solver."""
    def __init__(self,solver):
        self.inner=solver;self.target=None;self.records=[];self.last_sampled_key=None;self.receivers=None

    def __getattr__(self,name):return getattr(self.inner,name)

    def begin(self,hypothesis,event):
        self.target=np.asarray(hypothesis.xyz).copy();self.receivers=event.receivers;self.records=[];self.last_sampled_key=None

    def end(self):self.target=None

    def solve(self,model,source,*args,**kwargs):
        field=self.inner.solve(model,source,*args,**kwargs)
        if self.target is not None and np.array_equal(source,self.target):
            self.records.append((field,physical_a(model)))
        return field

    def sample(self,field,receivers):
        values=self.inner.sample(field,receivers)
        if self.target is not None and np.array_equal(field.source,self.target) and np.array_equal(receivers,self.receivers):
            self.last_sampled_key=field.key
        return values

    def trial_state(self,event,result=None,diagnostics=None):
        if result is not None:
            return result.field,physical_a(result.transaction)
        diagnostics=diagnostics or {}
        trace=diagnostics.get('inner_trace',[])
        wanted=trace[-1].get('travel_times_s') if trace else None
        for field,a in reversed(self.records):
            if self.last_sampled_key is not None and field.key!=self.last_sampled_key:continue
            if wanted is None or np.array_equal(self.sample(field,event.receivers),np.asarray(wanted)):
                return field,a
        raise RuntimeError('No captured physical field matches the rejected trial; telemetry would be inconsistent')


def _signature(state,event,solver,loss):
    rays=sorted(state.rays.items());cells=[];lengths=[];ray_ids=[]
    for rid,ray in rays:
        ray_ids.append(list(rid));ordered=sorted(ray.lengths)
        cells.append(ordered);lengths.extend(ray.lengths[c] for c in ordered)
    events=sorted(state.hypotheses)
    coordinates=np.asarray([state.hypotheses[e].xyz for e in events])
    origins=np.asarray([state.hypotheses[e].t0 for e in events])
    h=state.hypotheses.get(event.id,event.reference)
    tau=solver.sample(solver.solve(state,h.xyz),event.receivers)
    return dict(a=state.a.copy(),a_data=state.a_data.copy(),N=state.N.copy(),
        ray_ids=ray_ids,cells=cells,lengths=np.asarray(lengths),event_ids=events,xyz=coordinates,t0=origins,
        travel=np.asarray(tau),loss=float(loss))


def signatures_equal(a,b,settings):
    for key in ('ray_ids','cells','event_ids'):
        if a[key]!=b[key]:return False
    if not np.array_equal(a['N'],b['N']):return False
    tolerances=dict(a=settings.get('cycle_a_atol',1e-11),a_data=settings.get('cycle_a_atol',1e-11),
        lengths=settings.get('cycle_length_atol_km',1e-11),xyz=1e-10,
        t0=settings.get('cycle_time_atol_s',1e-11),travel=settings.get('cycle_time_atol_s',1e-11))
    for key,tol in tolerances.items():
        if np.shape(a[key])!=np.shape(b[key]) or not np.allclose(a[key],b[key],rtol=0,atol=tol):return False
    return bool(np.isclose(a['loss'],b['loss'],rtol=0,atol=settings.get('cycle_time_atol_s',1e-11)))


def cycle_summary(states,settings,display_limit=5):
    """Count full periods between completed states, never individual trials.

    A,B,A closes one candidate period. A,B,A,B,A confirms two complete cycles.
    A,A is stationary, not oscillatory. Whole repeated blocks are checked, so
    A,B,A,C,A,B,A,C,A is correctly recognized as two cycles of period four.
    """
    zero=dict(period=0,counter=0,complete_cycles_total=0,confirmed=False,stationary=False)
    n=len(states)
    if n<2:return zero
    equal=lambda i,j:signatures_equal(states[i],states[j],settings)
    if equal(n-1,n-2):return dict(zero,stationary=True)
    for period in range(2,(n-1)//2+1):
        if not all(equal(i,i+period) for i in range(n-1-2*period,n-period)):
            continue
        cycles=2;start=n-1-2*period
        while start-period>=0 and all(equal(i,i+period) for i in range(start-period,start+1)):
            cycles+=1;start-=period
        return dict(period=period,counter=min(cycles,display_limit),complete_cycles_total=cycles,
                    confirmed=True,stationary=False,counter_saturated=cycles>display_limit)
    for previous in range(n-3,-1,-1):
        if equal(previous,n-1):
            return dict(period=n-1-previous,counter=1,complete_cycles_total=1,confirmed=False,stationary=False)
    return zero


def _write_signature(group,state):
    for key in ('a','a_data','N','lengths','xyz','t0','travel'):
        group.create_dataset(key,data=state[key],compression='gzip')
    for key in ('ray_ids','cells','event_ids'):group.attrs[key]=json.dumps(state[key])
    group.attrs['loss']=state['loss']


def _read_signature(path):
    with h5py.File(path,'r') as h:
        g=h['outer_cycle_signature']
        value={key:g[key][:] for key in ('a','a_data','N','lengths','xyz','t0','travel')}
        value.update({key:json.loads(g.attrs[key]) for key in ('ray_ids','cells','event_ids')})
        value['loss']=float(g.attrs['loss'])
        return value


class IterationArchive:
    """Immutable self-contained HDF5 state after EVERY completed event search."""
    def __init__(self,folder,config):
        self.folder=Path(folder);self.root=self.folder/'iterations';self.root.mkdir(exist_ok=True)
        self.config=config
        self.index_path=self.root/'index.json'
        self.index=json.loads(self.index_path.read_text()) if self.index_path.exists() else {'iterations':[]}
        # A complete immutable HDF5 may have reached disk just before a crash
        # interrupted the separate index/latest-pointer update.
        known={r['iteration'] for r in self.index['iterations']};recovered=False
        for path in sorted(self.root.glob('iteration_*.hd5')):
            number=int(path.stem.split('_')[-1])
            if number in known:continue
            with h5py.File(path,'r') as h:
                if not h.attrs.get('complete_external_iteration'):continue
                meta=json.loads(h.attrs['metadata'])
                self.index['iterations'].append(dict(iteration=number,event_id=h.attrs['event_id'],file=path.name,
                    cohort=json.loads(h['outer_cycle_signature'].attrs['event_ids']),
                    accepted=bool(meta['history'][-1]['accepted']),oscillation=json.loads(h.attrs['outer_oscillation']),
                    reconstructed=bool(h.attrs.get('historically_reconstructed',False))))
                recovered=True
        if recovered:
            self.index['iterations'].sort(key=lambda r:r['iteration'])
            atomic_json(self.index_path,self.index)
            atomic_json(self.root/'latest.json',self.index['iterations'][-1])

    def cycle_before(self,event_id,active_ids):
        cohort=sorted(active_ids)
        records=[r for r in self.index['iterations'] if r['event_id']==event_id and r['cohort']==cohort]
        return records[-1]['oscillation'] if records else dict(period=0,counter=0,complete_cycles_total=0,confirmed=False,stationary=False)

    def finish(self,state,event,meta,solver,writer,truth,loss,*,reconstructed=False):
        number=len(meta['history']);path=self.root/f'iteration_{number:06d}.hd5'
        signature=_signature(state,event,solver,loss)
        existing=next((x for x in self.index['iterations'] if x['iteration']==number),None)
        if existing:
            if existing['event_id']!=event.id:raise ValueError('Iteration identity conflict')
            if not signatures_equal(_read_signature(path),signature,self.config['voxel_averaging']):
                raise ValueError('An immutable iteration archive has a different physical state')
            return existing['oscillation']
        if path.exists():raise ValueError('Unindexed complete iteration file; recover its index before writing')
        cohort=sorted(state.hypotheses)
        prior=[r for r in self.index['iterations'] if r['event_id']==event.id and r['cohort']==cohort]
        states=[_read_signature(self.root/r['file']) for r in prior]+[signature]
        oscillation=cycle_summary(states,self.config['voxel_averaging'])
        temp=self.root/f'.iteration_{number:06d}.staging.hd5'
        saved=deepcopy(meta);saved['outer_oscillation']=oscillation
        writer(temp,state,saved,truth)
        with h5py.File(temp,'a') as h:
            h.attrs['complete_external_iteration']=True
            h.attrs['external_iteration']=number;h.attrs['event_id']=event.id
            h.attrs.update(distance_unit='km',time_unit='s',slowness_unit='s/km',velocity_unit='km/s',
                           axes='X east, Y north, Z up',a_dimensionless=True)
            h.attrs['configuration_yaml']=__import__('yaml').safe_dump(self.config,sort_keys=False)
            for name in ('dataset_audit','origin_consistency_audit'):
                source=self.folder/(name+'.json')
                if source.exists():h.attrs[name+'_json']=source.read_text()
            h.attrs['outer_oscillation']=json.dumps(oscillation)
            h.attrs['historically_reconstructed']=reconstructed
            h.attrs['rng_provenance']='archive creation; completed Optuna searches restart from the configured independent sampler seed'
            g=h.require_group('grid')
            for key in ('centers','origin','spacing','depth','reference','minimum','maximum'):
                if key not in g:g.create_dataset(key,data=getattr(state.grid,key),compression='gzip')
            if 'model/velocity' not in h:h.create_dataset('model/velocity',data=1/state.slowness,compression='gzip')
            _write_signature(h.create_group('outer_cycle_signature'),signature)
            rng=h.create_group('rng')
            rng.create_dataset('python',data=np.frombuffer(pickle.dumps(random.getstate()),dtype=np.uint8))
            rng.create_dataset('numpy',data=np.frombuffer(pickle.dumps(np.random.get_state()),dtype=np.uint8))
            inputs=self.folder/'synthetic_inputs.hd5'
            if inputs.exists():
                with h5py.File(inputs,'r') as source:
                    group=h.create_group('synthetic_inputs')
                    for key in source:source.copy(key,group)
            h.flush()
        temp.replace(path)
        record=dict(iteration=number,event_id=event.id,file=path.name,cohort=cohort,
            accepted=bool(meta['history'][-1]['accepted']),oscillation=oscillation,reconstructed=reconstructed)
        self.index['iterations'].append(record);atomic_json(self.index_path,self.index)
        atomic_json(self.root/'latest.json',record)
        print('OUTER_ITERATION_COMPLETED '+json.dumps(record,ensure_ascii=False),flush=True)
        return oscillation


def _improvement(reference,value):
    if reference is None or not np.isfinite(reference):return None
    if reference==0:return 0. if value==0 else None
    return 100*(reference-value)/abs(reference)


class TrialLogger:
    """Print every pair and active voxel; normalized lengths avoid duplication."""
    def __init__(self,folder,event,base,solver,config,iteration,baseline,oscillation):
        self.folder=Path(folder);self.event=event;self.base=base;self.solver=solver;self.config=config
        self.iteration=iteration;self.best=float(baseline);self.baseline=float(baseline);self.oscillation=oscillation
        self.reference=base.hypotheses.get(event.id,event.reference)
        self.path=self.folder/'trial_details.jsonl.gz';self.folder.mkdir(parents=True,exist_ok=True)
        self.old_usage={}
        for rid,ray in base.rays.items():
            for cell in ray.lengths:self.old_usage.setdefault(cell,set()).add(rid[0])
        self.other_usage={c:events-{event.id} for c,events in self.old_usage.items() if events-{event.id}}

    def detail(self,hypothesis,parameters,*,result=None,diagnostics=None):
        field,a=self.solver.trial_state(self.event,result,diagnostics)
        from incremental_eikonal_inversion import engine
        rays=engine.extract(self.solver,field,self.event,hypothesis,parameters,self.config['rays'])
        return dict(field=field,a=a,rays=rays,
                    losses=dict(result.losses if result is not None else (diagnostics or {}).get('losses',{})))

    def emit(self,detail,hypothesis,parameters,score,stable,trial,*,phase='primary',parent=None,beta=None,elapsed=0.,diagnostics=None):
        emitted_at=time.perf_counter()
        event=self.event;old=self.base.rays;old_usage=self.old_usage
        usage={c:events.copy() for c,events in self.other_usage.items()}
        for ray in detail['rays']:
            for c in ray.lengths:usage.setdefault(c,set()).add(event.id)
        old_a=self.base.a.ravel();new_a=detail['a'].ravel();grid=self.base.grid
        changed_field=np.flatnonzero(old_a!=new_a)
        cells=sorted(set(usage)|set(old_usage)|set(map(int,changed_field)))
        slow=(grid.minimum+(grid.maximum-grid.minimum)*expit(detail['a'])).ravel()
        current_rays={r.station_id:r for r in detail['rays']}
        travel=self.solver.sample(detail['field'],event.receivers)
        predicted=hypothesis.t0+travel;errors=predicted-event.observed
        best_before=self.best
        if stable:self.best=min(self.best,float(score))
        delta=hypothesis.xyz-self.reference.xyz;catalog_delta=hypothesis.xyz-event.reference.xyz
        diagnostics=diagnostics or {}
        record=dict(schema='eikonal_trial_details_v1',event_id=event.id,iteration=self.iteration,
            trial=trial,phase=phase,parent_trial=parent,beta=beta,stable=bool(stable),
            X=float(hypothesis.xyz[0]),Y=float(hypothesis.xyz[1]),Z=float(hypothesis.xyz[2]),T0=float(hypothesis.t0),
            delta_X=float(delta[0]),delta_Y=float(delta[1]),delta_Z=float(delta[2]),delta_T0=float(hypothesis.t0-self.reference.t0),
            delta_from_catalog_xyz=catalog_delta.tolist(),delta_from_catalog_t0=float(hypothesis.t0-event.reference.t0),
            time_reference=event.anchor_utc,distance_unit='km',time_unit='s',slowness_unit='s/km',velocity_unit='km/s',
            current_loss=float(score),event_mse=float(np.mean(errors**2)),best_loss=self.best,best_loss_before=best_before,
            losses_by_event={k:float(v) for k,v in detail['losses'].items()},
            objective_definition='equal-event sum of event mean squared P-arrival residuals; pair MSEs are diagnostic views',
            loss_improvement_percent=_improvement(best_before,float(score)),
            best_loss_improvement_percent=_improvement(best_before,self.best),
            improvement_from_iteration_baseline_percent=_improvement(self.baseline,self.best),
            best_scope='stable feasible candidates of this completed-event search, initialized at committed common loss',
            oscillation_period=self.oscillation.get('period',0),oscillation_counter=self.oscillation.get('counter',0),
            complete_cycles_total=self.oscillation.get('complete_cycles_total',0),
            oscillation_scope='previous completed external iterations of this event in this cohort; never Optuna trials',
            inner_geometry_period=diagnostics.get('cycle_length',0),inner_geometry_state=diagnostics.get('convergence_state','converged'),
            execution_time_s=float(elapsed),execution_time_scope='numeric evaluation; END_TRIAL additionally reports telemetry wall time',
            active_voxels=len(usage),changed_slowness_voxels=changed_field.tolist(),
            voxel_length_convention='L1_IJK = lengths_by_station_km[station_1], L2_IJK likewise; missing station entries are exactly zero',
            usage_scope='committed active ray memberships with this candidate event replaced; other events are refreshed by the affected queue',
            ray_parameters={k:float(v) for k,v in parameters.items()},stations=[],pairs=[],voxels=[])
        station_changes={}
        for j,sid in enumerate(event.stations):
            ray=current_rays[sid];before=old.get((event.id,sid));before_lengths=before.lengths if before else {}
            now=set(ray.lengths);previous=set(before_lengths)
            length_changed={c for c in now&previous if ray.lengths[c]!=before_lengths[c]}
            station_changes[sid]=(now^previous)|length_changed
            record['stations'].append(dict(station=sid,tau=float(travel[j]),arrival=float(predicted[j]),observed=float(event.observed[j]),
                error=float(errors[j]),length_km=float(fsum(ray.lengths.values())),active_voxels=sorted(now),
                added_voxels=sorted(now-previous),removed_voxels=sorted(previous-now),length_changed_voxels=sorted(length_changed)))
        for i,j in combinations(range(len(event.stations)),2):
            first,second=record['stations'][i],record['stations'][j]
            a,b=set(first['active_voxels']),set(second['active_voxels'])
            record['pairs'].append(dict(pair_id=len(record['pairs']),station_1=first['station'],station_2=second['station'],
                tau_1=first['tau'],tau_2=second['tau'],T_1=first['arrival'],T_2=second['arrival'],
                T_1_obs=first['observed'],T_2_obs=second['observed'],error_1=first['error'],error_2=second['error'],
                L_1=first['length_km'],L_2=second['length_km'],active_voxels=sorted(a|b),common_voxels=sorted(a&b),
                changed_voxels=sorted(station_changes[first['station']]|station_changes[second['station']]),
                L1_IJK_column=first['station'],L2_IJK_column=second['station'],
                pair_mse=(first['error']**2+second['error']**2)/2))
        locks=getattr(self.base,'lock_mask',None)
        for c in cells:
            # A normalized table contains ALL pair-specific lengths exactly:
            # L1(cell)=lengths_by_station[pair.station_1], L2 likewise; default 0.
            lengths={sid:float(r.lengths[c]) for sid,r in current_rays.items() if c in r.lengths}
            i,j,k=map(int,np.unravel_index(c,grid.shape))
            record['voxels'].append(dict(voxel_id=c,I=i,J=j,K=k,
                a_old=float(old_a[c]),a_new=float(new_a[c]),delta_a=float(new_a[c]-old_a[c]),
                S=float(slow[c]),V=float(1/slow[c]),lengths_by_station_km=lengths,default_length_km=0.,
                Shared=len(lengths)>1,shared_between_events=len(usage.get(c,set()))>1,
                Events=sorted(usage.get(c,set())),events_before=sorted(old_usage.get(c,set())),
                currently_active=c in usage,locked=bool(locks.flat[c]) if locks is not None else False))
        payload=json.dumps(record,ensure_ascii=False,allow_nan=False,separators=(',',':'))
        with gzip.open(self.path,'at',encoding='utf-8',compresslevel=1) as stream:stream.write(payload+'\n')
        header={k:v for k,v in record.items() if k not in ('stations','pairs','voxels')}
        print('TRIAL '+json.dumps(header,ensure_ascii=False,allow_nan=False),flush=True)
        for kind in ('stations','pairs','voxels'):
            for row in record[kind]:print(kind[:-1].upper()+' '+json.dumps(row,ensure_ascii=False,allow_nan=False),flush=False)
        print('END_TRIAL '+json.dumps(dict(iteration=self.iteration,phase=phase,trial=trial,
            stations=len(record['stations']),pairs=len(record['pairs']),voxel_rows=len(record['voxels']),
            elapsed_including_telemetry_s=float(elapsed+time.perf_counter()-emitted_at))),flush=True)
        return record


class RotatingTrialConsole(io.TextIOBase):
    """Keep every emitted byte; compress closed segments, retain a live text file."""
    def __init__(self,path,max_bytes=32*1024*1024):
        self.path=Path(path);self.path.parent.mkdir(parents=True,exist_ok=True)
        for old in self.path.parent.glob('console_*.log'):
            self._compress(old)
        previous=[int(p.name.split('_')[1].split('.')[0]) for p in self.path.parent.glob('console_*.log*')
                  if p.name.split('_')[1].split('.')[0].isdigit()]
        self.sequence=max(previous,default=0)
        self.max_bytes=max_bytes;self.stream=self.path.open('a',encoding='utf-8')
        self.bytes=self.path.stat().st_size

    @staticmethod
    def _compress(path):
        final=path.with_suffix(path.suffix+'.gz');temp=final.with_suffix('.gz.tmp')
        with path.open('rb') as source,gzip.open(temp,'wb',compresslevel=1) as target:
            shutil.copyfileobj(source,target)
        temp.replace(final);path.unlink()

    def write(self,text):
        self.stream.write(text);self.bytes+=len(text.encode('utf-8'))
        if self.bytes>=self.max_bytes and text.endswith('\n'):
            self.stream.flush();self.stream.close();self.sequence+=1
            old=self.path.parent/f'console_{self.sequence:06d}.log'
            self.path.replace(old);self.stream=self.path.open('a',encoding='utf-8');self.bytes=0
            self._compress(old)
        return len(text)

    def flush(self):
        if hasattr(self,'stream') and not self.stream.closed:self.stream.flush()

    def close(self):
        self.flush()
        if hasattr(self,'stream'):self.stream.close()
        super().close()
