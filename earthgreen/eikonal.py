"""First-order Cartesian Eikonal FMM with an exact discrete adjoint.

Godunov upwind discretization, not a graph shortest-path surrogate. Geometry is
fixed. Derivatives are piecewise smooth: at changes of the active upwind stencil
there is no unique classical derivative. No rays are reconstructed or differentiated.
CPU uses a heap solve/reverse causal adjoint; CUDA uses device-native relaxation
and an implicit adjoint of the same stencil. Higher derivatives are unsupported.
"""
import heapq
import itertools
import math

import numpy as np
import torch
from torch.autograd.function import once_differentiable
from torch.nn import functional as F

from .model import EarthGreenNet


def interpolation(point, shape):
    point=np.asarray(point,dtype=float)
    if point.shape!=(3,) or not np.isfinite(point).all() or (point < -1e-10).any() or (point > np.asarray(shape)-1+1e-10).any():
        raise ValueError('Eikonal source/station lies outside the solver domain; no clipping or extrapolation is permitted')
    point=np.clip(point,0,np.asarray(shape)-1)
    base=np.minimum(np.floor(point).astype(int),np.asarray(shape)-2)
    fraction=point-base
    indices=[];weights=[]
    for bits in itertools.product((0,1),repeat=3):
        index=tuple(base+bits)
        weight=float(np.prod(np.where(bits,fraction,1-fraction)))
        indices.append(np.ravel_multi_index(index,shape));weights.append(weight)
    return np.asarray(indices),np.asarray(weights)


class _March(torch.autograd.Function):
    @staticmethod
    def forward(ctx, slowness, source, spacing):
        s=slowness.detach().cpu().double().numpy()
        shape=s.shape
        if s.ndim!=3 or min(shape)<2 or not np.isfinite(s).all() or (s<=0).any():
            raise ValueError('Eikonal requires a finite positive 3-D nodal slowness field')
        h=np.asarray(spacing,dtype=float)
        if h.shape!=(3,) or not np.isfinite(h).all() or (h<=0).any():raise ValueError('Invalid Eikonal grid spacing')
        source=np.asarray(source,dtype=float)
        seeds,source_weights=interpolation(source,shape)
        sflat=s.ravel();n=s.size
        times=np.full(n,np.inf);accepted=np.zeros(n,dtype=bool)
        parents=np.full((n,3),-1,dtype=np.int64);weights=np.zeros((n,3));ds=np.zeros(n)
        distances=np.linalg.norm((np.asarray(np.unravel_index(seeds,shape)).T-source)*h,axis=1)
        source_s=float(sflat[seeds]@source_weights)
        times[seeds]=distances*.5*(source_s+sflat[seeds])
        accepted[seeds]=True
        order=list(seeds);heap=[]
        strides=np.array([shape[1]*shape[2],shape[2],1])

        def neighbors(index):
            coord=np.unravel_index(index,shape)
            for axis,stride in enumerate(strides):
                if coord[axis]>0:yield index-int(stride)
                if coord[axis]+1<shape[axis]:yield index+int(stride)

        def update(index):
            coord=np.unravel_index(index,shape);values=[]
            for axis,stride in enumerate(strides):
                options=[]
                if coord[axis]>0 and accepted[index-stride]:options.append(index-int(stride))
                if coord[axis]+1<shape[axis] and accepted[index+stride]:options.append(index+int(stride))
                if options:
                    parent=min(options,key=lambda k:(times[k],k))
                    values.append((times[parent],h[axis],parent))
            if not values:return
            values.sort()
            active=[]
            for item in values:
                active.append(item)
                a=np.array([v[0] for v in active]);inverse_h2=np.array([1/v[1]**2 for v in active])
                # Shift by the smallest T to avoid cancellation at distant nodes.
                offset=a[0];shift=a-offset
                A=inverse_h2.sum();B=float(shift@inverse_h2)
                C=float((shift*shift)@inverse_h2)-sflat[index]**2
                root=offset+(B+math.sqrt(max(0.,B*B-A*C)))/A
                if len(active)==len(values) or root<=values[len(active)][0]:break
            if root < times[index]:
                times[index]=root;parents[index]=-1;weights[index]=0
                q=(root-a)*inverse_h2;denominator=q.sum()
                if denominator<=0:raise RuntimeError('Invalid causal Eikonal update')
                parents[index,:len(active)]=[v[2] for v in active]
                weights[index,:len(active)]=q/denominator
                ds[index]=sflat[index]/denominator
                heapq.heappush(heap,(root,index))

        for seed in seeds:
            for neighbor in neighbors(int(seed)):
                if not accepted[neighbor]:update(neighbor)
        while heap:
            time,index=heapq.heappop(heap)
            if accepted[index] or time!=times[index]:continue
            accepted[index]=True;order.append(index)
            for neighbor in neighbors(index):
                if not accepted[neighbor]:update(neighbor)
        if not accepted.all() or not np.isfinite(times).all():raise RuntimeError('Eikonal did not reach the entire grid')
        ctx.adjoint=(order,parents,weights,ds,seeds,source_weights,distances,shape)
        ctx.device,ctx.dtype=slowness.device,slowness.dtype
        return torch.as_tensor(times.reshape(shape),dtype=slowness.dtype,device=slowness.device)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        order,parents,weights,ds,seeds,source_weights,distances,shape=ctx.adjoint
        adjoint=grad_output.detach().cpu().double().numpy().ravel().copy()
        gradient=np.zeros_like(adjoint)
        for index in reversed(order[len(seeds):]):
            gradient[index]+=adjoint[index]*ds[index]
            for parent,weight in zip(parents[index],weights[index]):
                if parent>=0:adjoint[parent]+=adjoint[index]*weight
        seed_grad=adjoint[seeds]*distances*.5
        gradient[seeds]+=seed_grad
        gradient[seeds]+=source_weights*seed_grad.sum()
        return torch.as_tensor(gradient.reshape(shape),device=ctx.device,dtype=ctx.dtype),None,None


def nodal_slowness(cell_slowness):
    """Average adjacent cell values at vertices, with constant boundary extension."""
    padded=F.pad(cell_slowness[None,None],(1,1,1,1,1,1),mode='replicate')[0,0]
    shape=cell_slowness.shape
    return sum(padded[i:i+shape[0]+1,j:j+shape[1]+1,k:k+shape[2]+1]
               for i,j,k in itertools.product((0,1),repeat=3))/8


def solve(slowness, source_xyz, origin, spacing):
    """Return the vertex travel-time field. Source is a virtual T=0 point.

    The eight containing-cell vertices use local straight-segment quadrature as
    source initialization; elsewhere the discrete Eikonal equation is solved.
    This source-cell approximation converges under grid refinement.
    """
    source_index=(np.asarray(source_xyz)-np.asarray(origin))/np.asarray(spacing)
    nodes=nodal_slowness(slowness)
    if nodes.device.type=='cuda':
        from .eikonal_gpu import DeviceMarch
        return DeviceMarch.apply(nodes,source_index,tuple(spacing))
    return _March.apply(nodes,source_index,tuple(spacing))


def sample(field, point_xyz, origin, spacing):
    indices,weights=interpolation((np.asarray(point_xyz)-np.asarray(origin))/np.asarray(spacing),field.shape)
    return (field.flatten()[torch.as_tensor(indices,device=field.device)]*
            torch.as_tensor(weights,device=field.device,dtype=field.dtype)).sum()


class EikonalEarthGreenNet(EarthGreenNet):
    """One shared trainable 3-D field, with no external first-layer inputs."""
    def __init__(self, profiles, edges, geometry):
        super().__init__(*profiles,edges,reference_centered=False)
        self.a=torch.nn.Parameter(self.a.detach().reshape(geometry.shape))
        self.geometry=geometry
        self.solve_count=0

    @property
    def solver_backend(self):
        return 'cuda_godunov_discrete_adjoint' if self.a.is_cuda else 'cpu_fmm_discrete_adjoint'

    def slowness(self):
        # Same bounded sigmoid law, now on the complete cell grid.
        return (self.s_min+(self.s_max-self.s_min)*torch.sigmoid(self.a.flatten())).reshape(self.a.shape)

    def regularization(self,reduction='mean',*,prior_indices=None):
        s=self.slowness().flatten()
        spatial=(s[self.edges[:,0]]-s[self.edges[:,1]]).square().sum()
        prior=(s-self.s_ref).square().sum()
        if reduction=='mean':return spatial/max(1,len(self.edges)),prior/s.numel()
        if reduction=='sum':return spatial,prior
        raise ValueError('reduction must be mean or sum')

    def event_kernels(self, group, tensors):
        observations=[ray for pair in group for ray in pair[:2]]
        event=observations[0].event
        if any(ray.event!=event for ray in observations):raise ValueError('One Eikonal solve must contain one event')
        geometry=self.geometry
        field=solve(self.slowness(),geometry.sources[event],geometry.origin,geometry.spacing)
        self.solve_count+=1
        times={}
        kernels={}
        for ray in observations:
            if ray.station not in times:
                station=geometry.stations[(event,ray.station)]
                times[ray.station]=field.sum()*0 if np.array_equal(station,geometry.sources[event]) else sample(field,station,geometry.origin,geometry.spacing)
            kernels[id(ray)]=torch.exp(-2j*math.pi*tensors[id(ray)][2]*times[ray.station])
        return kernels

    def forward(self):
        return self.slowness()
