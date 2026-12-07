"""Constrained joint Eikonal inversion in explicitly scaled parameters."""
import time

import numpy as np
from scipy.optimize import lsq_linear

from ..wave_kernel_inversion.iterative_inversion import rms
from ..wave_kernel_inversion.svd_solver import contrasts, factor, update
from ..wave_kernel_inversion.resolution_analysis import resolution_stats


def blocks(models,model,sources,settings,mode):
    ne,ns = len(sources),len(models.stations)
    n = len(model)
    if mode=='source':
        slow = np.empty((ne* (ns-1),0))
    else:
        slow = contrasts(models.slow_j(model,sources))*settings['slowness_scale_s_per_km']
    if mode=='slowness':
        location = np.empty((ne*(ns-1),0))
    else:
        raw = models.source_j(model,sources,settings['source_derivative_km'])
        location = np.zeros((ne,ns,ne*2))
        for event in range(ne):
            location[event,:,event*2:event*2+2] = raw[event]
        location = contrasts(location)*settings['source_scale_km']
    return np.column_stack((slow,location)),slow,location


def step_for_box(inversion,design,residual,lower,upper,settings):
    step,fit = update(inversion,residual,settings['relative_cutoff'],settings['damping_s'])
    if (step>=lower).all() and (step<=upper).all():
        return step,fit,'SVD'
    keep = inversion.numerical & (inversion.s>=settings['relative_cutoff']*inversion.s[0])
    basis = inversion.u[:,keep]
    a = np.vstack((basis.T@design,settings['damping_s']*np.eye(design.shape[1])))
    b = np.r_[basis.T@residual,np.zeros(design.shape[1])]
    solution = lsq_linear(a,b,bounds=(lower,upper),tol=1e-10)
    if not solution.success:
        raise RuntimeError(f'bounded step failed: {solution.message}')
    return solution.x,fit,'bounded_retained_SVD'


def joint_fit(models,initial_slowness,initial_sources,observations,settings,mode):
    started = time.perf_counter()
    model,sources = initial_slowness.copy(),initial_sources.copy()
    target = contrasts(observations)
    ps,px = settings['slowness_scale_s_per_km'],settings['source_scale_km']
    bound = settings['relative_box']
    s_lo,s_hi = models.reference*(1-bound),models.reference*(1+bound)
    # Keep the location derivative stencil inside the physical domain.
    xy_min,xy_max = .08,models.config['domain_km']-.08
    loss = rms(target-contrasts(models.times(model,sources)))
    initial = loss
    history = []
    design,slow,location = blocks(models,model,sources,settings,mode)
    for k in range(settings['iterations']):
        residual = target-contrasts(models.times(model,sources))
        inv,seconds = factor(design)
        limits = []
        if mode!='source':
            limits.append(((s_lo-model)/ps,(s_hi-model)/ps))
        if mode!='slowness':
            limits.append((((xy_min-sources)/px).ravel(),((xy_max-sources)/px).ravel()))
        lower,upper = [np.concatenate(a) for a in zip(*limits)]
        step,fit,solver = step_for_box(inv,design,residual,lower,upper,settings)
        beta_used = 0.
        before = loss
        attempts = 0
        for beta in settings['beta']:
            attempts += 1
            if (beta*step<lower-1e-12).any() or (beta*step>upper+1e-12).any():
                continue
            n = slow.shape[1]
            new_model = model+beta*ps*step[:n] if n else model
            new_sources = sources+beta*px*step[n:].reshape(sources.shape) if location.shape[1] else sources
            trial = rms(target-contrasts(models.times(new_model,new_sources)))
            if trial<loss-1e-12:
                model,sources,loss,beta_used = new_model,new_sources,trial,beta
                design,slow,location = blocks(models,model,sources,settings,mode)
                break
        history.append(dict(iteration=k,loss_before_s=before,loss_after_s=loss,beta=beta_used,
                            svd_s=seconds,attempts=attempts,solver=solver,**resolution_stats(inv,fit)))
        if not beta_used:
            break
    inv,_ = factor(design)
    _,fit = update(inv,target-contrasts(models.times(model,sources)),settings['relative_cutoff'],settings['damping_s'])
    return model,sources,dict(initial_loss_s=initial,training_loss_s=loss,
                              elapsed_s=time.perf_counter()-started,
                              accepted_updates=sum(row['beta']>0 for row in history),
                              **resolution_stats(inv,fit)),history,(design,slow,location),fit['resolution_diagonal']


def score(models,model,sources,truth_voxels,true_sources,test_sources,test_p,*,acoustic=True):
    offset = sources-true_sources
    target = contrasts(test_p)
    result = dict(x_rmse_m=1000*np.sqrt(np.mean(offset[:,0]**2)),
                  z_rmse_m=1000*np.sqrt(np.mean(offset[:,1]**2)),
                  position_rms_m=1000*np.sqrt(np.mean(np.sum(offset**2,axis=1))),
                  relative_slowness_error_percent=(100*np.linalg.norm(model-truth_voxels)/np.linalg.norm(truth_voxels)
                                                   if model.shape==truth_voxels.shape else 0.),
                  eikonal_test_P_rmse_s=rms(contrasts(models.times(model,test_sources))-target))
    if acoustic:
        result['acoustic_test_P_rmse_s'] = rms(contrasts(models.predict('wave',model,test_sources))-target)
    return result
