"""Device-resident geometry/transforms for the unchanged float64 CUDA equations.

Godunov updates, source quadrature, interpolation, tolerances and convergence
check cadence match the existing CUDA implementation. Only operation placement,
fixed-geometry caching and transfer sizes change. No neural/autograd operations.
CPU tensors are supported solely to test these operators without a CUDA driver;
the production GPU path always requires CUDA and never falls back to CPU.
"""
from __future__ import annotations
from collections import OrderedDict
from dataclasses import dataclass
import itertools
from types import SimpleNamespace
import numpy as np
import torch
from eikonal_inversion.solver import interpolation
from eikonal_inversion.cuda_solver import godunov,neighbors,shifted,require_cuda

BACKEND_REVISION='device_geometry_v1'


class CellMap:
    """The solver's separable cell-to-node map as eight sparse weights per node."""
    def __init__(self,solver,device):
        self.cell_shape=solver.cell_shape;self.node_shape=solver.shape
        lo=[];hi=[];wl=[];wh=[]
        for matrix in solver.maps:
            low=np.argmax(matrix!=0,axis=1)
            high=matrix.shape[1]-1-np.argmax(matrix[:,::-1]!=0,axis=1)
            row=np.arange(len(matrix))
            lo.append(low);hi.append(high);wl.append(matrix[row,low])
            wh.append(np.where(high==low,0.,matrix[row,high]))
        coordinates=np.indices(solver.shape).reshape(3,-1)
        indices=[];weights=[]
        for bits in itertools.product((0,1),repeat=3):
            index=[(hi if bit else lo)[axis][coordinates[axis]] for axis,bit in enumerate(bits)]
            weight=np.prod([(wh if bit else wl)[axis][coordinates[axis]] for axis,bit in enumerate(bits)],axis=0)
            indices.append(np.ravel_multi_index(index,solver.cell_shape));weights.append(weight)
        self.ids=torch.as_tensor(np.asarray(indices).T.copy(),device=device,dtype=torch.int64)
        self.weights=torch.as_tensor(np.asarray(weights).T.copy(),device=device,dtype=torch.float64)

    def nodes(self,cells):
        return (cells.reshape(-1)[self.ids]*self.weights).sum(-1).reshape(self.node_shape)

    def transpose(self,nodes):
        result=nodes.new_zeros(int(np.prod(self.cell_shape)))
        result.scatter_add_(0,self.ids.reshape(-1),(nodes.reshape(-1,1)*self.weights).reshape(-1))
        return result.reshape(self.cell_shape)

    @property
    def bytes(self):return self.ids.numel()*self.ids.element_size()+self.weights.numel()*self.weights.element_size()


class ReceiverMap:
    """One cached gather/scatter pair for all receivers, including virtual T(source)=0."""
    def __init__(self,solver,source,receivers,device):
        receivers=np.asarray(receivers,dtype=float)
        if receivers.ndim!=2 or receivers.shape[1]!=3 or not len(receivers):
            raise ValueError('Expected a nonempty (N,3) receiver array')
        ids=[];weights=[]
        for receiver in receivers:
            index,weight=interpolation((receiver-solver.origin)/solver.spacing,solver.shape)
            if np.array_equal(receiver,source):weight=np.zeros_like(weight)
            ids.append(index);weights.append(weight)
        self.ids=torch.as_tensor(np.asarray(ids),device=device,dtype=torch.int64)
        self.weights=torch.as_tensor(np.asarray(weights),device=device,dtype=torch.float64)
        self.shape=solver.shape

    def sample(self,nodes):return (nodes.reshape(-1)[self.ids]*self.weights).sum(-1)

    def forcing(self,coefficients):
        if coefficients.numel()!=self.ids.shape[0]:raise ValueError('Receiver coefficient count mismatch')
        result=coefficients.new_zeros(int(np.prod(self.shape)))
        result.scatter_add_(0,self.ids.reshape(-1),(self.weights*coefficients.reshape(-1,1)).reshape(-1))
        return result.reshape(self.shape)

    @property
    def bytes(self):return self.ids.numel()*self.ids.element_size()+self.weights.numel()*self.weights.element_size()


@dataclass
class SourceGeometry:
    ids: torch.Tensor
    weights: torch.Tensor
    distances: torch.Tensor

    @property
    def bytes(self):return sum(t.numel()*t.element_size() for t in (self.ids,self.weights,self.distances))


@dataclass
class DeviceTape:
    times: torch.Tensor
    coefficients: torch.Tensor
    minus: torch.Tensor
    ds: torch.Tensor
    ids: torch.Tensor
    weights: torch.Tensor
    distances: torch.Tensor
    maximum: int

    def sample(self,receivers,source,origin,spacing):
        """Compatibility with Solver.sample; Forward uses its cached mapping."""
        solver=SimpleNamespace(shape=tuple(self.times.shape),origin=origin,spacing=spacing)
        geometry=ReceiverMap(solver,source,receivers,self.times.device)
        return geometry.sample(self.times).cpu().numpy()

    def adjoint(self,receiver_gradient):
        """Compatibility with Solver.backward; the optimized adapter stays on-device."""
        forcing=torch.as_tensor(receiver_gradient,device=self.times.device,dtype=torch.float64)
        return self.adjoint_device(forcing).cpu().numpy()

    def adjoint_device(self,forcing):
        """Original implicit adjoint, retaining its nodal gradient on the device."""
        adjoint=forcing.clone()
        for iteration in range(self.maximum):
            propagated=torch.zeros_like(adjoint)
            for axis in range(3):
                contribution=self.coefficients[axis]*adjoint
                left=torch.where(self.minus[axis],contribution,0.)
                right=torch.where(self.minus[axis],0.,contribution)
                propagated+=shifted(left,axis,1,0.)+shifted(right,axis,-1,0.)
            updated=forcing+propagated
            if iteration%8==7 or iteration==self.maximum-1:
                # One device scalar transfer instead of two host synchronizations.
                relative=(updated-adjoint).abs().max()/updated.abs().max().clamp(min=1.)
                if float(relative)<=1e-12:
                    adjoint=updated;break
            adjoint=updated
        else:raise RuntimeError('CUDA discrete adjoint did not converge; no gradient returned')
        gradient=adjoint*self.ds
        seed_grad=adjoint.reshape(-1)[self.ids]*self.distances*.5
        gradient.reshape(-1)[self.ids]+=seed_grad+self.weights*seed_grad.sum()
        return gradient

    def tangent_device(self,nodes):
        """Original tangent recurrence and tolerance, without copying its 3-D field out."""
        forcing=self.ds*nodes
        forcing.reshape(-1)[self.ids]=.5*self.distances*(nodes.reshape(-1)[self.ids]+nodes.reshape(-1)[self.ids]@self.weights)
        d=forcing.clone()
        for iteration in range(self.maximum):
            updated=forcing.clone()
            for axis in range(3):
                parent=torch.where(self.minus[axis],shifted(d,axis,-1,0.),shifted(d,axis,1,0.))
                updated+=self.coefficients[axis]*parent
            if iteration%8==7:
                relative=(updated-d).abs().max()/updated.abs().max().clamp(min=1.)
                if float(relative)<1e-12:
                    d=updated;break
            d=updated
        else:raise RuntimeError('CUDA tangent did not converge; no unchecked sensitivity used')
        return d


class Backend:
    """Bounded geometry caches plus device-native nodal and receiver operators."""
    def __init__(self,solver,capacity,memory_budget_mb,*,device='cuda'):
        self.device=torch.device(device)
        if self.device.type=='cuda':require_cuda()
        self.solver=solver;self.capacity=capacity
        self.memory_budget_bytes=memory_budget_mb*1024**2
        self.cell_map=CellMap(solver,self.device)
        self.sources=OrderedDict();self.receivers=OrderedDict()
        self.inverse=torch.tensor(1/solver.spacing**2,device=self.device,dtype=torch.float64).reshape(3,1,1,1)
        self.domain_length=float(np.dot(np.asarray(solver.shape)-1,solver.spacing)+2*np.sum(solver.spacing))
        self.maximum=max(128,2*int(np.prod(solver.shape)))
        self._check_memory()

    def _check_memory(self):
        total=self.cell_map.bytes+sum(v.bytes for v in self.sources.values())+sum(v.bytes for v in self.receivers.values())
        if total>self.memory_budget_bytes:raise MemoryError('GPU geometry caches exceed the configured memory budget')

    def _remember(self,cache,key,value):
        cache[key]=value
        while len(cache)>self.capacity:cache.popitem(last=False)
        self._check_memory()
        return value

    def source_geometry(self,source):
        source=np.asarray(source,dtype=float);key=source.tobytes()
        if key in self.sources:self.sources.move_to_end(key);return self.sources[key]
        q=(source-self.solver.origin)/self.solver.spacing
        ids,weights=interpolation(q,self.solver.shape)
        distances=np.linalg.norm((np.asarray(np.unravel_index(ids,self.solver.shape)).T-q)*self.solver.spacing,axis=1)
        geometry=SourceGeometry(torch.as_tensor(ids,device=self.device),
            torch.as_tensor(weights,device=self.device,dtype=torch.float64),
            torch.as_tensor(distances,device=self.device,dtype=torch.float64))
        return self._remember(self.sources,key,geometry)

    def receiver_geometry(self,source,receivers):
        source=np.asarray(source,dtype=float);receivers=np.asarray(receivers,dtype=float)
        key=(source.tobytes(),receivers.shape,receivers.tobytes())
        if key in self.receivers:self.receivers.move_to_end(key);return self.receivers[key]
        return self._remember(self.receivers,key,ReceiverMap(self.solver,source,receivers,self.device))

    def clear(self):
        self.sources.clear();self.receivers.clear()

    def tensor(self,array):return torch.as_tensor(np.asarray(array),device=self.device,dtype=torch.float64)

    def solve(self,slowness,source):
        """Same Godunov forward; upload cells once and interpolate on the device."""
        slowness=np.asarray(slowness,dtype=float)
        if slowness.shape!=self.solver.cell_shape or not np.isfinite(slowness).all() or (slowness<=0).any():
            raise ValueError('Finite positive cell slowness required')
        s=self.cell_map.nodes(self.tensor(slowness));g=self.source_geometry(source)
        seed_s=s.reshape(-1)[g.ids]
        seed_times=.5*g.distances*(seed_s+seed_s@g.weights)
        bound=float(s.max())*self.domain_length+1.
        times=torch.full_like(s,bound);times.reshape(-1)[g.ids]=seed_times
        for iteration in range(self.maximum):
            updated=torch.minimum(times,godunov(times,s,self.inverse,bound))
            updated.reshape(-1)[g.ids]=seed_times
            if iteration%8==7 or iteration==self.maximum-1:
                if float((updated-times).abs().max())<=1e-12:
                    times=updated;break
            times=updated
        else:raise RuntimeError('CUDA Eikonal did not converge; no approximate solution returned')
        parent,minus=neighbors(times,bound)
        q=(times-parent).clamp(min=0)*self.inverse
        denominator=q.sum(0).clamp(min=torch.finfo(s.dtype).tiny)
        coefficients=q/denominator;coefficients.reshape(3,-1)[:,g.ids]=0
        ds=s/denominator;ds.reshape(-1)[g.ids]=0
        return DeviceTape(times,coefficients,minus,ds,g.ids,g.weights,g.distances,self.maximum)

    def sample(self,tape,source,receivers):
        return self.receiver_geometry(source,receivers).sample(tape.times).cpu().numpy()

    def tangent(self,tape,source,receivers,delta_s):
        nodes=self.cell_map.nodes(self.tensor(delta_s))
        delta_t=tape.tangent_device(nodes)
        # Transfer N station values, not the complete numerical grid.
        return self.receiver_geometry(source,receivers).sample(delta_t).cpu().numpy()

    def backward(self,tape,source,receivers,coefficients):
        forcing=self.receiver_geometry(source,receivers).forcing(self.tensor(coefficients))
        gradient=tape.adjoint_device(forcing)
        # Apply the transpose cell map before the required SciPy/NumPy boundary.
        return self.cell_map.transpose(gradient).cpu().numpy()
