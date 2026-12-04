"""Shared stopping/reporting and completed-evaluation budget behavior."""
from __future__ import annotations
from dataclasses import dataclass
import logging
import time
import numpy as np
from ..forward.eikonal import SolveBudgetExceeded

@dataclass
class Result:
    a: np.ndarray
    metrics: dict
    history: list
    termination: str
    solves: int
    adjoints: int
    wall_s: float
    initial_loss: float | None = None

def optimize(objective,initial_a,method,config) -> Result:
    """Never return a partially evaluated or nonfinite model after budget exhaustion."""
    a=np.asarray(initial_a,dtype=float).copy();forward=objective.forward
    start=time.perf_counter();solves=forward.solves;adjoints=forward.adjoints
    forward.limit=solves+config['optimizer']['max_solves_per_trial']
    history=[];best=[a.copy(),None]
    def evaluate(x,gradient=True):
        f,g,m=objective.evaluate(x,gradient)
        if not np.isfinite(f) or (g is not None and not np.isfinite(g).all()):raise RuntimeError('Nonfinite objective/gradient')
        if best[1] is None or f<best[1]['total']:best[:]=[np.asarray(x).reshape(a.shape).copy(),m.copy()]
        return f,g,m
    def record(x,iteration):
        _,g,m=evaluate(x)
        row=dict(iteration=iteration,**m,gradient_norm=float(np.linalg.norm(g)),solves=forward.solves-solves)
        history.append(row);logging.info('%s iteration=%d total=%.7g data=%.7g solves=%d',method,iteration,m['total'],m['data'],row['solves'])
    try:
        initial_loss,_,_=evaluate(a)
        if method=='lbfgsb':
            from .lbfgsb import run
        elif method=='lsqr':
            from .iterative_lsqr import run
        else:raise ValueError('Unknown optimization kernel')
        termination=run(objective,a,config,evaluate,record)
    except SolveBudgetExceeded:
        if best[1] is None:raise
        termination='Eikonal solve budget exhausted; returned best completely evaluated model'
    finally:forward.limit=None
    return Result(best[0].copy(),best[1],history,str(termination),forward.solves-solves,
                  forward.adjoints-adjoints,time.perf_counter()-start,float(initial_loss))
