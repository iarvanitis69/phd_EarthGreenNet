"""Compact, actual 3-D homogeneous acoustic propagation benchmark."""
import time

import numpy as np


def benchmark():
    n,steps,dx,dt,v = 49,420,.04,.002,4.5
    index=np.arange(n)
    edge=np.minimum(index,index[::-1])
    thickness=np.minimum(np.minimum(edge[:,None,None],edge[None,:,None]),edge[None,None,:])
    sponge=np.exp(-90*dt*np.maximum(0,1-thickness/10)**3).astype(np.float32)
    previous=np.zeros((n,n,n),dtype=np.float32)
    now=previous.copy()
    center=n//2
    probes=np.array([[center+8,center,center],[center,center+8,center],[center,center,center+8]])
    trace=np.empty((steps,len(probes)))
    time_s=dt*(np.arange(steps)+1)
    z=(np.pi*5*(time_s-.4))**2
    pulse=(1-2*z)*np.exp(-z)
    courant=(v*dt/dx)**2
    assert np.sqrt(courant)<1/np.sqrt(3)
    begin=time.perf_counter()
    for i,force in enumerate(pulse):
        next_wave=np.zeros_like(now)
        inside=now[1:-1,1:-1,1:-1]
        laplacian=(now[2:,1:-1,1:-1]+now[:-2,1:-1,1:-1]+now[1:-1,2:,1:-1]+
                   now[1:-1,:-2,1:-1]+now[1:-1,1:-1,2:]+now[1:-1,1:-1,:-2]-6*inside)
        damping=sponge[1:-1,1:-1,1:-1]
        next_wave[1:-1,1:-1,1:-1]=damping*(2*inside-damping*previous[1:-1,1:-1,1:-1]+courant*laplacian)
        next_wave[center,center,center]+=force
        previous,now=now,next_wave
        trace[i]=now[tuple(probes.T)]
    elapsed=time.perf_counter()-begin
    if not np.isfinite(trace).all() or abs(trace).max()==0:
        raise RuntimeError('3-D benchmark did not propagate a finite signal')
    return dict(grid_nodes_per_axis=n,steps=steps,dx_km=dx,dt_s=dt,courant=v*dt/dx,elapsed_s=elapsed,
                symmetry_max_fraction=np.max(abs(trace-trace[:,:1]))/np.max(abs(trace)),
                cpu_or_gpu='CPU',scope='3D propagation only; no source derivatives or inversion')
