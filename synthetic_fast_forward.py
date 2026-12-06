"""Execution acceleration for synthetic scaling, with unchanged FMM/repair math.

Only full marching and local stencil loops are compiled. Off-grid seeds, nodal
mapping, interpolation, dependency repair, cache and ray tracing are inherited
from the existing solver. No adjoint is used. Mandatory equivalence checks run
before the synthetic inversion. The production package is not edited.
"""
from __future__ import annotations

import ctypes as ct
import hashlib
from pathlib import Path
import subprocess
from collections import OrderedDict
from dataclasses import replace
import json
import numpy as np
from incremental_eikonal_inversion.eikonal import Eikonal
from incremental_eikonal_inversion.rays import extract as original_extract
from incremental_eikonal_inversion.state import Transaction
from incremental_eikonal_inversion.state import Ray
from eikonal_inversion.solver import interpolation

_D=ct.POINTER(ct.c_double);_I=ct.POINTER(ct.c_int64);_B=ct.POINTER(ct.c_ubyte)


def library():
    source=Path(__file__).with_name('synthetic_fmm_reference.cpp')
    digest=hashlib.sha256(source.read_bytes()).hexdigest()[:20]
    output=Path('/tmp')/f'earthgreen_synthetic_fmm_{digest}.so'
    if not output.exists():
        subprocess.run(['g++','-std=c++17','-O2','-ffp-contract=off','-shared','-fPIC',
                        str(source),'-o',str(output)],check=True,capture_output=True,text=True)
    lib=ct.CDLL(str(output))
    lib.godunov_fmm.argtypes=[ct.c_int64]*3+[_D,_D,ct.c_int64,_I,_D,_D,_I]
    lib.godunov_fmm.restype=ct.c_int
    lib.godunov_stencil.argtypes=[ct.c_int64]*3+[_D,ct.c_int64,_D,_D,_B,_D,_I]
    lib.godunov_stencil.restype=ct.c_int
    lib.godunov_repair.argtypes=[ct.c_int64]*3+[_D,_D,_D,_D,_I,ct.c_int64,_I,_D,
        ct.c_double,ct.c_double,ct.c_int64,_D,_I,_B]
    lib.godunov_repair.restype=ct.c_int
    lib.curved_trace.argtypes=[ct.c_int64]*3+[_D,_D,_D,_D,_D,ct.c_double,ct.c_double,ct.c_int64,ct.c_int64,_D]
    lib.curved_trace.restype=ct.c_int64
    lib.curved_voxel_lengths.argtypes=[ct.c_int64]*3+[_D,_D,ct.c_int64,_D,_D]
    lib.curved_voxel_lengths.restype=ct.c_int
    return lib


class FastEikonal(Eikonal):
    """Numerically equivalent execution adapter, independent of production code."""
    def __init__(self,grid,settings):
        # 100 unchanged earlier sources must fit at once. Content-addressed
        # entries remain bounded by the existing RAM check; this changes only
        # cache capacity, not any search or numerical tolerance.
        execution_settings=dict(settings,cache_entries=max(128,settings['cache_entries']))
        super().__init__(grid,execution_settings);self.lib=library()
        self._inv=np.ascontiguousarray(self.inv_h2,dtype=np.float64)
        self._receiver_cache=OrderedDict();self._node_transaction=None;self._node_revision=None;self._node_snapshot=None

    def node_values(self,model):
        """A trial revision has the same nodal S for every earlier event source."""
        if isinstance(model,Transaction) and hasattr(model,'execution_revision'):
            revision=model.execution_revision
            if self._node_transaction is model and self._node_revision==revision:return self._node_snapshot
            result=super().node_values(model)
            self._node_transaction=model;self._node_revision=revision;self._node_snapshot=result
            return result
        return super().node_values(model)

    def sample(self,field,receivers):
        """Reuse exact fixed trilinear receiver stencils; retain the same dot."""
        receivers=np.asarray(receivers,dtype=float);key=(receivers.shape,receivers.tobytes())
        if key not in self._receiver_cache:
            self._receiver_cache[key]=[interpolation((r-self.origin)/self.spacing,self.shape) for r in receivers]
            if len(self._receiver_cache)>256:self._receiver_cache.popitem(last=False)
        self._receiver_cache.move_to_end(key)
        at_source=np.all(receivers==field.source,axis=1);times=field.times.ravel()
        return np.asarray([0. if same else times[ids]@w for same,(ids,w) in zip(at_source,self._receiver_cache[key])])

    def full(self,nodes,source):
        s=np.ascontiguousarray(nodes,dtype=np.float64).ravel()
        seeds,values=self.seeds(source,s)
        seeds=np.ascontiguousarray(seeds,dtype=np.int64);values=np.ascontiguousarray(values)
        times=np.empty(len(s));parents=np.empty((len(s),3),dtype=np.int64)
        rc=self.lib.godunov_fmm(*self.shape,self._inv.ctypes.data_as(_D),s.ctypes.data_as(_D),
            len(seeds),seeds.ctypes.data_as(_I),values.ctypes.data_as(_D),times.ctypes.data_as(_D),parents.ctypes.data_as(_I))
        if rc:raise RuntimeError('Compiled reference FMM failed to reach every node')
        return times,parents,np.ones(len(s),dtype=bool)

    def stencil(self,index,times,slowness,accepted=None):
        value=ct.c_double();parents=np.empty(3,dtype=np.int64)
        accepted_ptr=accepted.ctypes.data_as(_B) if accepted is not None else None
        n=self.lib.godunov_stencil(*self.shape,self._inv.ctypes.data_as(_D),index,
            times.ctypes.data_as(_D),slowness.ctypes.data_as(_D),accepted_ptr,ct.byref(value),parents.ctypes.data_as(_I))
        return value.value,tuple(int(x) for x in parents[:n])

    def repair(self,previous,nodes,source):
        """Compiled execution of the unchanged dependency-invalidation algorithm."""
        s=np.ascontiguousarray(nodes,dtype=np.float64).ravel()
        seeds,values=self.seeds(source,s)
        seeds=np.ascontiguousarray(seeds,dtype=np.int64);values=np.ascontiguousarray(values)
        times=np.empty(len(s));parents=np.empty((len(s),3),dtype=np.int64)
        recomputed=np.empty(len(s),dtype=np.uint8)
        rc=self.lib.godunov_repair(*self.shape,self._inv.ctypes.data_as(_D),s.ctypes.data_as(_D),
            previous.nodal_slowness.ctypes.data_as(_D),previous.times.ctypes.data_as(_D),previous.parents.ctypes.data_as(_I),
            len(seeds),seeds.ctypes.data_as(_I),values.ctypes.data_as(_D),self.settings['invalidation_fallback_fraction'],
            self.settings['update_tolerance_s'],self.settings['max_relaxations_per_node'],
            times.ctypes.data_as(_D),parents.ctypes.data_as(_I),recomputed.ctypes.data_as(_B))
        if rc:
            reason={1:'large dependency cone',2:'repair relaxation budget',3:'repair residual failed'}[rc]
            return (*self.full(nodes,source),'full',reason)
        return times,parents,recomputed.astype(bool),'incremental',''


def verify_equivalence(grid,settings,seed=13,samples=6):
    """Compare full fields, causal parents and dependency repairs on both signs."""
    rng=np.random.default_rng(seed);original=Eikonal(grid,settings);fast=FastEikonal(grid,settings)
    rows=[]
    for k in range(samples):
        slow=grid.reference*(1+rng.uniform(-.12,.12,grid.shape))
        source=grid.origin+rng.uniform(.02,.98,3)*np.asarray(grid.shape)*grid.spacing
        old=original.solve(slow,source,force_full=True);new=fast.solve(slow,source,force_full=True)
        np.testing.assert_allclose(new.times,old.times,rtol=0,atol=2e-13)
        np.testing.assert_array_equal(new.parents,old.parents)
        receivers=np.vstack((source,grid.origin+rng.uniform(.02,.98,(12,3))*np.asarray(grid.shape)*grid.spacing))
        np.testing.assert_array_equal(fast.sample(new,receivers),original.sample(old,receivers))
        changed=slow.copy();changed.flat[k%changed.size]*=1.04 if k%2 else .96
        repaired=fast.solve(changed,source,new)
        # Also compare directly with the ORIGINAL incremental implementation,
        # including its causal dependencies and reused-node mask.
        old_repair=original.solve(changed,source,old)
        full=original.solve(changed,source,force_full=True)
        np.testing.assert_allclose(repaired.times,old_repair.times,rtol=0,atol=2e-13)
        np.testing.assert_array_equal(repaired.recomputed,old_repair.recomputed)
        np.testing.assert_array_equal(repaired.parents,old_repair.parents)
        np.testing.assert_allclose(repaired.times,full.times,rtol=0,atol=1e-10)
        rows.append(dict(full_max_error_s=float(np.max(abs(old.times-new.times))),
            repair_max_error_s=float(np.max(abs(repaired.times-full.times))),repair_mode=repaired.mode,
            original_full_s=old.wall_s,compiled_full_s=new.wall_s))
    return dict(passed=True,samples=rows,definition='same Godunov stencil, same off-grid seeds, same source and slowness; unchanged dependency repair')


class CachedRayTracing:
    """Exact immutable geometry cache; a-ray scalars/t0 never enter its key."""
    def __init__(self,entries=128,compiled=False):
        self.cache=OrderedDict();self.entries=entries;self.hits=0;self.misses=0;self.compiled=compiled

    def __call__(self,solver,field,event,hypothesis,parameters,settings,model=None):
        key=(field.key,event.id,event.receivers.tobytes(),event.stations,json.dumps(settings,sort_keys=True))
        if key in self.cache:
            self.hits+=1;self.cache.move_to_end(key);prototypes=self.cache[key]
        else:
            self.misses+=1
            prototypes=(compiled_extract(solver,field,event,hypothesis,settings) if self.compiled else
                        original_extract(solver,field,event,hypothesis,{s:0. for s in event.stations},settings))
            self.cache[key]=prototypes
            while len(self.cache)>self.entries:self.cache.popitem(last=False)
        rays=[]
        for r,obs in zip(prototypes,event.observed):
            ids=np.asarray(list(r.lengths),dtype=int)
            values=(model.slowness_values(ids) if isinstance(model,Transaction) else
                    model.slowness.ravel()[ids] if model is not None else np.zeros(len(ids)))
            rays.append(replace(r,contribution=parameters[r.station_id],
                residual=float(hypothesis.t0+r.travel_time-obs),
                sampled_slowness={int(c):float(s) for c,s in zip(ids,values)} if model is not None else {}))
        return rays


def compiled_extract(solver,field,event,hypothesis,settings):
    """Same downhill steps and exact segment intersections, in compiled loops."""
    lib=solver.lib;result=[];travel=solver.sample(field,event.receivers)
    origin=np.ascontiguousarray(solver.origin);spacing=np.ascontiguousarray(solver.spacing)
    source=np.ascontiguousarray(hypothesis.xyz);g=solver.grid
    for sid,receiver,tau,obs in zip(event.stations,event.receivers,travel,event.observed):
        receiver=np.ascontiguousarray(receiver);path=np.empty((settings['max_steps']+2,3))
        n=lib.curved_trace(*solver.shape,field.times.ctypes.data_as(_D),origin.ctypes.data_as(_D),spacing.ctypes.data_as(_D),
            source.ctypes.data_as(_D),receiver.ctypes.data_as(_D),settings['step_fraction'],settings['source_radius_cells'],
            settings['max_steps'],settings['backtracks'],path.ctypes.data_as(_D))
        if n<0:raise RuntimeError('Compiled execution of curved ray tracing failed: '+str(n))
        path=path[:n].copy();lengths=np.empty(g.shape)
        lib.curved_voxel_lengths(*g.shape,g.origin.ctypes.data_as(_D),g.spacing.ctypes.data_as(_D),n,
            path.ctypes.data_as(_D),lengths.ctypes.data_as(_D))
        np.testing.assert_allclose(float(lengths.sum()),float(np.linalg.norm(np.diff(path,axis=0),axis=1).sum()),rtol=1e-10,atol=1e-10)
        ids=np.flatnonzero(lengths.ravel()>0)
        result.append(Ray(event.id,sid,0.,path,{int(c):float(lengths.flat[c]) for c in ids},float(tau),float(hypothesis.t0+tau-obs),field.key))
    return result


def verify_rays(solver,events,slowness,settings):
    """Verify curved geometry and cell memberships, not only scalar ray times."""
    rows=[]
    for event in events:
        h=event.reference;field=solver.solve(slowness,h.xyz,force_full=True)
        original=original_extract(solver,field,event,h,{s:0. for s in event.stations},settings)
        accelerated=compiled_extract(solver,field,event,h,settings)
        for old,new in zip(original,accelerated):
            np.testing.assert_allclose(new.path,old.path,rtol=0,atol=1e-10)
            assert set(new.lengths)==set(old.lengths)
            np.testing.assert_allclose([new.lengths[c] for c in old.lengths],list(old.lengths.values()),rtol=0,atol=1e-10)
            rows.append(dict(event=event.id,station=old.station_id,
                max_path_difference_km=float(np.max(abs(new.path-old.path))),
                max_length_difference_km=float(max(abs(new.lengths[c]-old.lengths[c]) for c in old.lengths))))
    return dict(passed=True,rays=rows)
