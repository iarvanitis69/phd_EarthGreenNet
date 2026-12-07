"""Independent analytic L-BFGS-B starts and conditional common-speed profiles."""
from __future__ import annotations

import time
import numpy as np
from scipy.optimize import minimize

from .backend import Objective


def minimize_from(objective:Objective,initial:np.ndarray,velocity_bounds,settings:dict):
    """Every call owns its initial vector; no state is inherited between starts."""
    bounds=[(-1.,1.)]*(len(initial)-int(objective.fixed_velocity is None))
    if objective.fixed_velocity is None:
        bounds.append(tuple(velocity_bounds))
    start=time.perf_counter();cpu=time.process_time()
    result=minimize(objective,initial.copy(),jac=True,method='L-BFGS-B',bounds=bounds,
        options=dict(maxiter=settings['max_iterations'],maxfun=settings['max_function_evaluations'],
                     gtol=settings['gradient_tolerance'],ftol=settings['relative_function_tolerance'],
                     maxcor=settings['max_corrections'],maxls=settings['max_line_search_steps']))
    elapsed=time.perf_counter()-start;cpu=time.process_time()-cpu
    value,gradient=objective(result.x);hypotheses=objective.hypotheses.copy();losses=objective.event_losses.copy()
    projected=gradient.copy()
    for i,(lo,hi) in enumerate(bounds):
        if (result.x[i]<=lo+1e-10 and projected[i]>0) or (result.x[i]>=hi-1e-10 and projected[i]<0):
            projected[i]=0.
    info=dict(success=bool(result.success),status=int(result.status),termination=str(result.message),
              iterations=int(result.nit),evaluations=int(result.nfev),wall_s=elapsed,cpu_s=cpu,
              solver_objective_sse_s2=float(value),projected_gradient_infinity_norm=float(np.max(abs(projected))))
    return result.x.copy(),hypotheses,losses,gradient,info


def profile_point(problem,mask,velocity,seeds,velocity_bounds,settings):
    """Refit all 400 source variables at prescribed V, choosing by observed SSE.

    Source blocks are independent at fixed V. Combining the best fitted block
    from each seed is valid and improves the finite-multistart profile envelope.
    A final L-BFGS-B polish still refits all sources with that same fixed V.
    """
    objective=Objective(problem,mask,float(velocity));solutions=[];records=[];losses=[]
    start=time.perf_counter()
    for seed in seeds:
        params,h,event_losses,g,info=minimize_from(objective,np.asarray(seed[:-1]),velocity_bounds,settings)
        solutions.append(params.reshape(-1,4));records.append(info);losses.append(event_losses)
    losses=np.asarray(losses);winner=np.argmin(losses,axis=0)
    mixed=np.asarray(solutions)[winner,np.arange(len(winner))].ravel()
    params,h,event_losses,g,info=minimize_from(objective,mixed,velocity_bounds,settings)
    # A numerical failed line search must not displace a better feasible seed.
    mixed_loss=float(np.min(losses,axis=0).sum())
    if info['solver_objective_sse_s2']>mixed_loss+1e-12:
        params=mixed;value,g=objective(params);h=objective.hypotheses.copy()
        info=dict(info,solver_objective_sse_s2=float(value),polish_reverted_to_better_feasible_seed=True)
    return params,h,g,dict(info,wall_s=time.perf_counter()-start,source_seed_results=records)
