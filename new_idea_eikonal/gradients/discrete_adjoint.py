"""Exact derivatives of the reused discrete equations, including source seeds."""
from __future__ import annotations
import numpy as np
from eikonal_inversion.solver import interpolation

def tangent(forward,tape,source,receivers,delta_s: np.ndarray) -> np.ndarray:
    """Apply dT/dS without finite differences or a dense station-by-voxel matrix."""
    solver=forward.solver
    if solver.device=='gpu':return forward.gpu.tangent(tape,source,receivers,delta_s)
    nodes=solver.nodes(delta_s)
    if solver.device=='cpu':
        d=np.zeros_like(tape.times).ravel();n=nodes.ravel()
        d[tape.seeds]=.5*tape.distances*(n[tape.seeds]+n[tape.seeds]@tape.source_weights)
        for index in tape.order[len(tape.seeds):]:
            d[index]=tape.ds[index]*n[index]
            for parent,weight in zip(tape.parents[index],tape.weights[index]):
                if parent>=0:d[index]+=weight*d[parent]
        d=d.reshape(tape.times.shape)
    values=[]
    for receiver in receivers:
        if np.array_equal(receiver,source):values.append(0.);continue
        ids,weights=interpolation((receiver-solver.origin)/solver.spacing,solver.shape)
        values.append(d.ravel()[ids]@weights)
    return np.asarray(values)
