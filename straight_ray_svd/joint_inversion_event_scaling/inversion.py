"""Nonlinear Phase A inversion using the previous scaled joint system."""
from dataclasses import dataclass
import time

import numpy as np
from scipy.linalg import lstsq,solve
from scipy.optimize import lsq_linear

from ..joint_hypocenter_sensitivity.identifiability import spectrum
from ..joint_hypocenter_sensitivity.inversion import blocks
from ..wave_kernel_inversion.svd_solver import contrasts


@dataclass(frozen=True)
class Variant:
    name: str
    damping: float
    cutoff: float
    smoothing: float = 0.
    bounded: bool = True
    start_amplitude: float = 0.


def spatial_operator(shape,columns):
    """First differences of the dimensionless voxel updates on shared faces."""
    n=np.prod(shape)
    ids=np.arange(n).reshape(shape)
    edges=np.vstack([np.column_stack((ids[:-1].ravel(),ids[1:].ravel())),
                     np.column_stack((ids[:,:-1].ravel(),ids[:,1:].ravel()))])
    matrix=np.zeros((len(edges),columns))
    matrix[np.arange(len(edges)),edges[:,0]]=1
    matrix[np.arange(len(edges)),edges[:,1]]=-1
    return matrix


def initial_model(models,amplitude):
    n,m,_=models.grid.shape
    x,z=np.meshgrid((np.arange(n)+.5)/n,(np.arange(m)+.5)/m,indexing='ij')
    perturbation=np.cos(2*np.pi*x)*np.sin(2*np.pi*z)
    return models.reference*(1+amplitude*perturbation.ravel())


def rms(values):
    return float(np.sqrt(np.mean(values**2)))


def _cost(models,model,sources,target,settings,variant,smoother):
    residual=target-contrasts(models.times(model,sources))
    relative=(model-models.reference)/settings['slowness_scale_s_per_km']
    roughness=smoother[:,:len(model)]@relative
    return residual,(residual@residual+roughness@roughness)/len(target)


def step_for_design(design,residual,lower,upper,variant,smoother,scaled_model):
    begin=time.perf_counter()
    u,s,vt,num,eff=spectrum(design,variant.cutoff)
    svd_s=time.perf_counter()-begin
    values=s[eff]
    vectors=vt[eff].T
    target=u[:,eff].T@residual
    step=vectors@(values/(values**2+variant.damping**2)*target)
    box_active=variant.bounded and ((step<lower).any() or (step>upper).any())
    if not variant.smoothing and not box_active:
        return step,svd_s,'svd'
    retained=values[:,None]*vt[eff]
    parts=[retained]
    rhs=[target]
    if variant.damping:
        parts.append(variant.damping*np.eye(design.shape[1]))
        rhs.append(np.zeros(design.shape[1]))
    if variant.smoothing:
        parts.append(smoother)
        rhs.append(-smoother@scaled_model)
    matrix,b=np.vstack(parts),np.concatenate(rhs)
    if not variant.bounded:
        return lstsq(matrix,b,lapack_driver='gelsy')[0],svd_s,'spatial_least_squares'
    answer=lsq_linear(matrix,b,bounds=(lower,upper),tol=1e-8,method='bvls',max_iter=200)
    if not answer.success:
        raise RuntimeError(f'bounded least squares: {answer.message}')
    return answer.x,svd_s,'bounded_retained_svd'


def fit(models,sources,observations,settings,mode,variant):
    begin=time.perf_counter()
    sources=sources.copy()
    reference=models.reference
    model=initial_model(models,variant.start_amplitude)
    n=len(model)
    scale_s,scale_x=settings['slowness_scale_s_per_km'],settings['source_scale_km']
    target=contrasts(observations)
    columns=n+(2*len(sources) if mode=='joint' else 0)
    smoother=variant.smoothing*spatial_operator(models.grid.shape[:2],columns) if variant.smoothing else np.zeros((0,columns))
    radius=settings['relative_box']
    s_lo,s_hi=reference*(1-radius),reference*(1+radius)
    t0=time.perf_counter()
    design,js,jx=blocks(models,model,sources,settings,mode)
    initial_jacobian_s=time.perf_counter()-t0
    residual,cost=_cost(models,model,sources,target,settings,variant,smoother)
    initial_loss=rms(residual)
    history=[]
    termination='iteration_limit'
    for k in range(settings['iterations']):
        tick=time.perf_counter()
        lower,upper=(s_lo-model)/scale_s,(s_hi-model)/scale_s
        if mode=='joint':
            lower=np.r_[lower,((.08-sources)/scale_x).ravel()]
            upper=np.r_[upper,((models.config['domain_km']-.08-sources)/scale_x).ravel()]
        start_model=np.r_[(model-reference)/scale_s,np.zeros(columns-n)]
        step,svd_s,solver=step_for_design(design,residual,lower,upper,variant,smoother,start_model)
        previous=rms(residual)
        previous_cost=cost
        accepted=0.
        jac_s=0.
        rejected=0
        for beta in settings['beta']:
            change=beta*step
            if (variant.bounded and ((change[:n]<lower[:n]-1e-12).any() or (change[:n]>upper[:n]+1e-12).any())
                or (change[n:]<lower[n:]-1e-12).any() or (change[n:]>upper[n:]+1e-12).any()):
                rejected+=1
                continue
            trial_model=model+change[:n]*scale_s
            if np.any(trial_model<=0):
                rejected+=1
                continue
            trial_sources=sources+scale_x*change[n:].reshape(sources.shape) if mode=='joint' else sources
            try:
                trial_residual,trial_cost=_cost(models,trial_model,trial_sources,target,settings,variant,smoother)
                if trial_cost>=cost-1e-16:
                    rejected+=1
                    continue
                t0=time.perf_counter()
                candidate=blocks(models,trial_model,trial_sources,settings,mode)
                jac_s=time.perf_counter()-t0
            except (RuntimeError,ValueError):
                rejected+=1
                continue
            model,sources,residual,cost=trial_model,trial_sources,trial_residual,trial_cost
            design,js,jx=candidate
            accepted=beta
            break
        history.append(dict(iteration=k,loss_before_s=previous,loss_after_s=rms(residual),
                            objective_before_s2=previous_cost,objective_after_s2=cost,beta=accepted,
                            rejected_trials=rejected,solver=solver,svd_s=svd_s,
                            rebuild_jacobian_s=jac_s,iteration_s=time.perf_counter()-tick))
        if not accepted:
            termination='no_acceptable_descent_step'
            break
    return model,sources,design,js,jx,smoother,history,dict(training_initial_rmse_s=initial_loss,
                training_rmse_s=rms(residual),final_objective_s2=cost,termination=termination,
                elapsed_s=time.perf_counter()-begin,initial_jacobian_s=initial_jacobian_s,
                accepted_updates=sum(row['beta']>0 for row in history))
