"""CUDA Godunov relaxation and analytic implicit adjoint, without a neural model.

Torch is used only for float64 GPU array operations, not neural layers,
autograd, optimizers or trainable tensors. Converges to the same first-order
discrete equations as the independent CPU Fast Marching implementation.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import torch

from .solver import interpolation


def require_cuda() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError('device: gpu requires a CUDA-enabled PyTorch installation and an accessible NVIDIA GPU. No CPU fallback was used.')


def shifted(value, axis: int, direction: int, fill: float):
    shape = list(value.shape); shape[axis] = 1
    boundary = value.new_full(shape, fill)
    selection = [slice(None)]*value.ndim
    selection[axis] = slice(None, -1) if direction == -1 else slice(1, None)
    return torch.cat((boundary, value[tuple(selection)]), axis) if direction == -1 else torch.cat((value[tuple(selection)], boundary), axis)


def neighbors(times, bound: float):
    minus = torch.stack([shifted(times, axis, -1, bound) for axis in range(3)])
    plus = torch.stack([shifted(times, axis, 1, bound) for axis in range(3)])
    return torch.minimum(minus, plus), minus <= plus


def godunov(times, slowness, inverse_h2, bound: float):
    values, _ = neighbors(times, bound)
    ordered, indices = values.sort(dim=0, stable=True)
    inverse = inverse_h2.expand_as(values).gather(0, indices)
    offset = ordered[0]
    relative = ordered-offset
    aa = inverse.cumsum(0); bb = (relative*inverse).cumsum(0)
    cc = (relative.square()*inverse).cumsum(0)-slowness.square()
    roots = offset+(bb+torch.sqrt(torch.clamp(bb.square()-aa*cc, min=0)))/aa
    return torch.where(roots[0] <= ordered[1], roots[0], torch.where(roots[1] <= ordered[2], roots[1], roots[2]))


@dataclass
class CudaTape:
    times: torch.Tensor
    coefficients: torch.Tensor
    minus: torch.Tensor
    ds: torch.Tensor
    ids: torch.Tensor
    weights: torch.Tensor
    distances: torch.Tensor
    maximum: int

    def sample(self, receivers, source, origin, spacing) -> np.ndarray:
        values = []
        for receiver in receivers:
            if np.array_equal(receiver, source):
                values.append(self.times.new_tensor(0.))
            else:
                ids, weights = interpolation((receiver-origin)/spacing, self.times.shape)
                indices = torch.as_tensor(ids, device='cuda')
                values.append(self.times.flatten()[indices] @ torch.as_tensor(weights, device='cuda'))
        return torch.stack(values).cpu().numpy()

    def adjoint(self, receiver_gradient: np.ndarray) -> np.ndarray:
        forcing = torch.as_tensor(receiver_gradient, device='cuda', dtype=torch.float64)
        adjoint = forcing.clone()
        converged = False
        for iteration in range(self.maximum):
            propagated = torch.zeros_like(adjoint)
            for axis in range(3):
                contribution = self.coefficients[axis]*adjoint
                left = torch.where(self.minus[axis], contribution, 0.)
                right = torch.where(self.minus[axis], 0., contribution)
                propagated += shifted(left, axis, 1, 0.)+shifted(right, axis, -1, 0.)
            updated = forcing+propagated
            if iteration % 8 == 7 or iteration == self.maximum-1:
                if float((updated-adjoint).abs().max()) <= 1e-12*max(1., float(updated.abs().max())):
                    adjoint = updated; converged = True; break
            adjoint = updated
        if not converged:
            raise RuntimeError('CUDA discrete adjoint did not converge; inversion prohibited.')
        gradient = adjoint*self.ds
        seed_grad = adjoint.flatten()[self.ids]*self.distances*.5
        gradient.flatten()[self.ids] += seed_grad+self.weights*seed_grad.sum()
        return gradient.cpu().numpy()


def cuda_march(slowness: np.ndarray, source_index: np.ndarray, spacing: np.ndarray) -> CudaTape:
    require_cuda()
    if not np.isfinite(slowness).all() or (slowness <= 0).any():
        raise ValueError('Finite positive slowness required.')
    s = torch.as_tensor(slowness, device='cuda', dtype=torch.float64)
    seeds, weights = interpolation(source_index, slowness.shape)
    distances = np.linalg.norm((np.asarray(np.unravel_index(seeds, slowness.shape)).T-source_index)*spacing, axis=1)
    ids = torch.as_tensor(seeds, device='cuda')
    weights = torch.as_tensor(weights, device='cuda')
    distances = torch.as_tensor(distances, device='cuda')
    seed_times = .5*distances*(s.flatten()[ids] + s.flatten()[ids] @ weights)
    bound = float(s.max())*(np.dot(np.asarray(s.shape)-1, spacing)+2*np.sum(spacing))+1.
    times = torch.full_like(s, bound); times.flatten()[ids] = seed_times
    inverse = s.new_tensor(1/np.asarray(spacing)**2).reshape(3, 1, 1, 1)
    maximum = max(128, 2*s.numel())
    converged = False
    for iteration in range(maximum):
        updated = torch.minimum(times, godunov(times, s, inverse, bound))
        updated.flatten()[ids] = seed_times
        if iteration % 8 == 7 or iteration == maximum-1:
            if float((updated-times).abs().max()) <= 1e-12:
                times = updated; converged = True; break
        times = updated
    if not converged:
        raise RuntimeError('CUDA Eikonal did not converge; inversion prohibited.')
    parent, minus = neighbors(times, bound)
    q = (times-parent).clamp(min=0)*inverse
    denominator = q.sum(0).clamp(min=torch.finfo(s.dtype).tiny)
    coefficients = q/denominator
    coefficients.reshape(3, -1)[:, ids] = 0
    ds = s/denominator; ds.flatten()[ids] = 0
    return CudaTape(times, coefficients, minus, ds, ids, weights, distances, maximum)
