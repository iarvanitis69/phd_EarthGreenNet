"""Fixed-model GPU operator comparison only; never runs an inversion/optimizer.

Run manually: python new_idea_eikonal/reports/benchmark_gpu_operators.py
Uses synthetic fixed arrays (20x20x5 cells, 8 receivers), not seismic input files.
The legacy tangent below preserves the pre-optimization implementation.
"""
from __future__ import annotations
import json
from pathlib import Path
import statistics
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import numpy as np
import torch
from eikonal_inversion.solver import Solver,interpolation
from eikonal_inversion.cuda_solver import require_cuda,shifted
from new_idea_eikonal.forward.gpu_backend import Backend


def legacy_tangent(solver,tape,source,receivers,direction):
    n=torch.as_tensor(solver.nodes(direction),device='cuda',dtype=torch.float64)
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
    else:raise RuntimeError('Legacy tangent did not converge')
    values=[];d=d.cpu().numpy()
    for receiver in receivers:
        if np.array_equal(receiver,source):values.append(0.);continue
        ids,weights=interpolation((receiver-solver.origin)/solver.spacing,solver.shape)
        values.append(d.ravel()[ids]@weights)
    return np.asarray(values)


def measure(function,repeats=7):
    for _ in range(2):function()
    values=[]
    for _ in range(repeats):
        torch.cuda.synchronize();start=time.perf_counter();function();torch.cuda.synchronize()
        values.append(time.perf_counter()-start)
    return dict(median_ms=statistics.median(values)*1000,minimum_ms=min(values)*1000,
                maximum_ms=max(values)*1000,repeats=repeats)


def main():
    require_cuda();rng=np.random.default_rng(42)
    shape=(20,20,5);solver=Solver(shape,np.zeros(3),np.full(3,5.),device='gpu')
    backend=Backend(solver,2,1024)
    s=.2+rng.uniform(-.01,.01,size=shape);source=np.array([58.66723,54.28284,12.])
    receivers=rng.uniform([20.,20.,23.],[80.,80.,24.8],size=(8,3))
    direction=rng.normal(size=shape)*.01;weights=rng.normal(size=len(receivers))
    old_tape=solver.solve(s,source);new_tape=backend.solve(s,source)
    old_values=(solver.sample(old_tape,receivers,source),legacy_tangent(solver,old_tape,source,receivers,direction),
                solver.backward(old_tape,receivers,source,weights))
    new_values=(backend.sample(new_tape,source,receivers),backend.tangent(new_tape,source,receivers,direction),
                backend.backward(new_tape,source,receivers,weights))
    errors={}
    for name,before,after in zip(('times','JVP','gradient'),old_values,new_values):
        np.testing.assert_allclose(before,after,rtol=1e-9,atol=1e-10)
        errors[name]=float(np.max(np.abs(before-after)))
    old=lambda:(solver.sample(old_tape,receivers,source),legacy_tangent(solver,old_tape,source,receivers,direction),
                solver.backward(old_tape,receivers,source,weights))
    new=lambda:(backend.sample(new_tape,source,receivers),backend.tangent(new_tape,source,receivers,direction),
                backend.backward(new_tape,source,receivers,weights))
    timings={}
    for name,before,after in (
            ('forward',lambda:solver.solve(s,source),lambda:backend.solve(s,source)),
            ('sample_JVP_VJP',old,new)):
        timings[name]=dict(legacy=measure(before),optimized=measure(after))
        timings[name]['median_speed_ratio']=timings[name]['legacy']['median_ms']/timings[name]['optimized']['median_ms']
    result=dict(kind='fixed synthetic operator microbenchmark; no parameter updates',
                GPU=torch.cuda.get_device_name(),torch_version=torch.__version__,dtype='float64',
                cells=shape,nodes=solver.shape,receivers=len(receivers),absolute_errors=errors,timings=timings,
                inversion_executed=False,optuna_executed=False,optimizer_executed=False,
                caveat='Warm caches, seven repetitions, shared GPU. Ratios are local measurements, not guaranteed end-to-end speedup or GPU utilization.')
    path=Path(__file__).with_name('gpu_operator_benchmark.json')
    path.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))

if __name__=='__main__':main()
