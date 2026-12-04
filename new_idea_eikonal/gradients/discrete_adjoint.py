"""Exact derivatives of the reused discrete equations, including source seeds."""
from __future__ import annotations
import numpy as np
from eikonal_inversion.solver import interpolation

def tangent(forward,tape,source,receivers,delta_s: np.ndarray) -> np.ndarray:
    """Apply dT/dS without finite differences or a dense station-by-voxel matrix."""
    solver=forward.solver;nodes=solver.nodes(delta_s)
    if solver.device=='cpu':
        d=np.zeros_like(tape.times).ravel();n=nodes.ravel()
        d[tape.seeds]=.5*tape.distances*(n[tape.seeds]+n[tape.seeds]@tape.source_weights)
        for index in tape.order[len(tape.seeds):]:
            d[index]=tape.ds[index]*n[index]
            for parent,weight in zip(tape.parents[index],tape.weights[index]):
                if parent>=0:d[index]+=weight*d[parent]
        d=d.reshape(tape.times.shape)
    else:
        import torch
        from eikonal_inversion.cuda_solver import shifted
        n=torch.as_tensor(nodes,device='cuda',dtype=torch.float64)
        forcing=tape.ds*n
        forcing.flatten()[tape.ids]=.5*tape.distances*(n.flatten()[tape.ids]+n.flatten()[tape.ids]@tape.weights)
        d=forcing.clone()
        for iteration in range(tape.maximum):
            updated=forcing.clone()
            for axis in range(3):
                parent=torch.where(tape.minus[axis],shifted(d,axis,-1,0.),shifted(d,axis,1,0.))
                updated+=tape.coefficients[axis]*parent
            if iteration%8==7 and float((updated-d).abs().max())<1e-12*max(1.,float(updated.abs().max())):
                d=updated;break
            d=updated
        else:raise RuntimeError('CUDA tangent did not converge; no unchecked sensitivity used')
        d=d.cpu().numpy()
    values=[]
    for receiver in receivers:
        if np.array_equal(receiver,source):values.append(0.);continue
        ids,weights=interpolation((receiver-solver.origin)/solver.spacing,solver.shape)
        values.append(d.ravel()[ids]@weights)
    return np.asarray(values)
