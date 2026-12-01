"""Device-native Eikonal relaxation and implicit discrete adjoint.

All field arithmetic stays on the input device. The CUDA path solves the same
first-order Godunov equations/source initialization as the CPU FMM reference.
Convergence is required; incomplete solves raise rather than supplying gradients.
"""
import numpy as np
import torch
from torch.autograd.function import once_differentiable


def shifted(value,axis,direction,fill):
    shape=list(value.shape);shape[axis]=1
    boundary=value.new_full(shape,fill)
    selected=[slice(None)]*3
    if direction==-1:
        selected[axis]=slice(None,-1)
        return torch.cat((boundary,value[tuple(selected)]),dim=axis)
    selected[axis]=slice(1,None)
    return torch.cat((value[tuple(selected)],boundary),dim=axis)


def neighbors(times,bound):
    minus=torch.stack([shifted(times,axis,-1,bound) for axis in range(3)])
    plus=torch.stack([shifted(times,axis,1,bound) for axis in range(3)])
    return torch.minimum(minus,plus),minus<=plus


def godunov(times,slowness,inverse_h2,bound):
    values,_=neighbors(times,bound)
    ordered,indices=values.sort(dim=0,stable=True)
    inv=inverse_h2.expand_as(values).gather(0,indices)
    offset=ordered[0]
    relative=ordered-offset
    A=inv.cumsum(0);B=(relative*inv).cumsum(0)
    C=(relative.square()*inv).cumsum(0)-slowness.square()
    roots=offset+(B+torch.sqrt(torch.clamp(B.square()-A*C,min=0)))/A
    return torch.where(roots[0]<=ordered[1],roots[0],torch.where(roots[1]<=ordered[2],roots[1],roots[2]))


class DeviceMarch(torch.autograd.Function):
    @staticmethod
    def forward(ctx,slowness,source,spacing):
        from .eikonal import interpolation
        if slowness.ndim!=3 or min(slowness.shape)<2 or not torch.isfinite(slowness).all() or not (slowness>0).all():
            raise ValueError('Eikonal requires a finite positive 3-D nodal slowness field')
        h=np.asarray(spacing,dtype=float)
        if h.shape!=(3,) or not np.isfinite(h).all() or (h<=0).any():raise ValueError('Invalid Eikonal grid spacing')
        shape=tuple(slowness.shape)
        # Only the fixed geometry is constructed on CPU; S, T and adjoints stay on device.
        seeds,weights=interpolation(source,shape)
        distances=np.linalg.norm((np.asarray(np.unravel_index(seeds,shape)).T-np.asarray(source))*h,axis=1)
        ids=torch.as_tensor(seeds,device=slowness.device)
        weights=torch.as_tensor(weights,device=slowness.device,dtype=slowness.dtype)
        distances=torch.as_tensor(distances,device=slowness.device,dtype=slowness.dtype)
        flat=slowness.flatten()
        seed_times=.5*distances*(flat[ids]+(flat[ids]*weights).sum())
        # A finite global supersolution avoids inf-inf cancellation in the quadratic.
        length=float(np.dot(np.asarray(shape)-1,h)+2*h.sum())
        bound=float(slowness.max())*length+1.
        times=torch.full_like(slowness,bound);times.flatten()[ids]=seed_times
        inv=slowness.new_tensor(1/h**2).reshape(3,1,1,1)
        tolerance=1e-12 if slowness.dtype==torch.float64 else 2e-6
        maximum=max(128,2*slowness.numel())
        converged=False
        for iteration in range(maximum):
            updated=torch.minimum(times,godunov(times,slowness,inv,bound))
            updated.flatten()[ids]=seed_times
            if iteration%8==7 or iteration==maximum-1:
                change=float((updated-times).abs().max())
                if change<=tolerance:
                    times=updated;converged=True;break
            times=updated
        if not converged:raise RuntimeError('GPU Eikonal did not converge; no approximate gradient was returned')
        parents,choose_minus=neighbors(times,bound)
        q=(times-parents).clamp(min=0)*inv
        denominator=q.sum(0)
        denominator=denominator.clamp(min=torch.finfo(slowness.dtype).tiny)
        coefficients=q/denominator
        coefficients.reshape(3,-1)[:,ids]=0
        ds=slowness/denominator;ds.flatten()[ids]=0
        ctx.save_for_backward(coefficients,choose_minus,ds,ids,weights,distances)
        ctx.maximum=maximum;ctx.tolerance=tolerance
        return times

    @staticmethod
    @once_differentiable
    def backward(ctx,grad_output):
        coefficients,choose_minus,ds,ids,weights,distances=ctx.saved_tensors
        adjoint=grad_output.clone()
        converged=False
        for iteration in range(ctx.maximum):
            propagated=torch.zeros_like(adjoint)
            for axis in range(3):
                contribution=coefficients[axis]*adjoint
                toward_minus=torch.where(choose_minus[axis],contribution,0.)
                toward_plus=torch.where(choose_minus[axis],0.,contribution)
                propagated=propagated+shifted(toward_minus,axis,1,0.)+shifted(toward_plus,axis,-1,0.)
            updated=grad_output+propagated
            if iteration%8==7 or iteration==ctx.maximum-1:
                change=float((updated-adjoint).abs().max())
                scale=max(1.,float(updated.abs().max()))
                if change<=ctx.tolerance*scale:
                    adjoint=updated;converged=True;break
            adjoint=updated
        if not converged:raise RuntimeError('GPU Eikonal adjoint did not converge')
        gradient=adjoint*ds
        seed_grad=adjoint.flatten()[ids]*distances*.5
        gradient.flatten()[ids]+=seed_grad+weights*seed_grad.sum()
        return gradient,None,None
