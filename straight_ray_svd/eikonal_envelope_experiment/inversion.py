"""Shared truncated, damped SVD steps with a physical box and forward search."""
import time

import numpy as np

from ..wave_kernel_inversion.iterative_inversion import line_search, rms
from ..wave_kernel_inversion.resolution_analysis import errors, resolution_stats
from ..wave_kernel_inversion.svd_solver import bounded_update, contrasts, factor, update


def filtered_bounded_step(matrix,residual,model,reference,lower,upper,inversion,config):
    step,fit = update(inversion,residual,config['relative_cutoff'],config['damping_km'])
    feasible = np.all(model+step >= lower) and np.all(model+step <= upper)
    if feasible or not fit['effective_rank']:
        return step,fit,'svd'
    keep = inversion.numerical & (inversion.s>=config['relative_cutoff']*inversion.s[0])
    basis = inversion.u[:,keep]
    step = bounded_update(basis.T@matrix,basis.T@residual,model,reference,
                          config['relative_box'],config['damping_km'])
    return step,fit,'box_constrained_retained_svd'


def invert(models,method,sources,observations,out,config):
    start = time.perf_counter()
    ref = models.reference
    lower,upper = ref*(1-config['relative_box']),ref*(1+config['relative_box'])
    target = contrasts(observations)
    model = ref.copy()
    raw = models.matrix(method,model,sources)
    matrix = contrasts(raw)
    loss = rms(target-contrasts(models.predict(method,model,sources)))
    initial = loss
    history,attempts = [],[]
    termination = 'iteration_limit'
    for k in range(config['iterations']):
        tick = time.perf_counter()
        residual = target-contrasts(models.predict(method,model,sources))
        inversion,svd_s = factor(matrix)
        step,fit,solver = filtered_bounded_step(matrix,residual,model,ref,lower,upper,inversion,config)
        trial,objective,beta,search = line_search(
            models,method,model,sources,target,step,config['beta'],loss,(lower,upper))
        item = out.create_group(f'iteration_{k}')
        item['input_model'] = model
        item['proposed_step'] = step
        item['output_model'] = trial
        item['singular_values_km'] = inversion.s
        item['resolution_diagonal'] = fit['resolution_diagonal']
        row = dict(iteration=k,loss_before_s=loss,loss_after_s=objective,beta=beta,
                   step_solver=solver,svd_s=svd_s,**resolution_stats(inversion,fit))
        if beta:
            model,loss = trial,objective
            # Recompute at every accepted model, including the final update.
            raw = models.matrix(method,model,sources)
            matrix = contrasts(raw)
        row['iteration_s'] = time.perf_counter()-tick
        item.attrs.update(row)
        attempts.extend(dict(iteration=k,beta=x,loss_s=y,status=z) for x,y,z in search)
        history.append(row)
        if not beta:
            termination = 'no_acceptable_descent_step'
            break
    inversion,svd_s = factor(matrix)
    _,fit = update(inversion,target-contrasts(models.predict(method,model,sources)),
                   config['relative_cutoff'],config['damping_km'])
    out['estimated_slowness'] = model
    out['raw_final_jacobian_km'] = raw
    out['final_weighted_A_km'] = matrix
    out['final_singular_values_km'] = inversion.s
    out['final_resolution_diagonal'] = fit['resolution_diagonal']
    out['final_null_space_diagonal'] = fit['null_space_diagonal']
    summary = dict(training_initial_rmse_s=initial,training_final_rmse_s=loss,
                   accepted_updates=sum(row['beta']>0 for row in history),termination=termination,
                   elapsed_s=time.perf_counter()-start,final_svd_s=svd_s,**resolution_stats(inversion,fit))
    out.attrs.update(summary)
    return model,summary,history,attempts


def score_model(models,estimate,truth,test_sources,test_p):
    target = contrasts(test_p)
    result = errors(estimate,truth,np.ones(len(estimate),dtype=bool))
    for method in ('wave','eikonal'):
        result[f'{method}_test_P_rmse_s'] = rms(contrasts(models.predict(method,estimate,test_sources))-target)
    return result
