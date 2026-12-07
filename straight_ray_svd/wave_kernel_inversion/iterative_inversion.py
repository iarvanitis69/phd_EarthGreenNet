"""Locally relinearized inversions and actual-forward line searches."""
import time

import numpy as np

from .svd_solver import bounded_update, contrasts, factor, update
from .resolution_analysis import errors, resolution_stats


METHODS = ('straight','eikonal','wave')


def rms(residual):
    return float(np.sqrt(np.mean(residual**2)))


def line_search(models, forward, model, sources, target, step, betas, current_loss, bounds=None):
    rows = []
    for beta in betas:
        trial = model+beta*step
        if bounds is not None and (np.any(trial<bounds[0]-1e-12) or np.any(trial>bounds[1]+1e-12)):
            rows.append((beta,np.nan,'outside_box'))
            continue
        if np.any(trial<=0):
            rows.append((beta,np.nan,'nonpositive'))
            continue
        try:
            loss = rms(target-contrasts(models.predict(forward,trial,sources)))
        except ValueError as exc:
            rows.append((beta,np.nan,str(exc)))
            continue
        if loss < current_loss-1e-12:
            rows.append((beta,loss,'accepted'))
            return trial,loss,beta,rows
        rows.append((beta,loss,'no_decrease'))
    return model,current_loss,0.,rows


class Jacobians:
    def __init__(self, models, wave):
        self.models,self.wave = models,wave
        self.cache = {}

    def event(self, method, model, source):
        key = (method,model.tobytes(),tuple(source))
        if key not in self.cache:
            if method=='wave':
                data = self.wave.get(model,source)[1]
            elif method=='straight':
                data = self.models.straight(source)
            elif method=='eikonal':
                data = self.models.eikonal(model,source)[1]
            else:
                raise ValueError(method)
            self.cache[key] = data
        return self.cache[key]

    def get(self, method, model, sources):
        return np.asarray([self.event(method,model,source) for source in sources])


def invert(models, jacobians, method, forward, sources, b, archive, *, iterations, bounded=False):
    config = models.config
    ref = models.reference
    bound = config['relative_box']
    limits = (ref*(1-bound),ref*(1+bound)) if bounded else None
    model = ref.copy()
    history, attempts = [], []
    stop = 'iteration_limit'
    for k in range(iterations):
        started = time.perf_counter()
        predictions = models.predict(forward,model,sources)
        residual = b-contrasts(predictions)
        initial = rms(residual)
        tick = time.perf_counter()
        jac = jacobians.get(method,model,sources)
        jac_time = time.perf_counter()-tick
        matrix = contrasts(jac)
        inversion,svd_time = factor(matrix)
        step,fit = update(inversion,residual,config['relative_cutoff'],config['damping_km'])
        if bounded:
            step = bounded_update(matrix,residual,model,ref,bound,config['damping_km'])
        if initial <= 1e-12:
            next_model,loss,beta,trial_rows = model,initial,0.,[]
            stop = 'zero_residual'
        else:
            next_model,loss,beta,trial_rows = line_search(
                models,forward,model,sources,b,step,config['beta'],initial,limits)
            if not beta:
                stop = 'no_acceptable_descent_step'
        group = archive.create_group(f'iteration_{k}')
        for name,value in dict(input_model=model,output_model=next_model,raw_J=jac,weighted_A=matrix,
                               singular_values_km=inversion.s,resolution_diagonal=fit['resolution_diagonal'],
                               null_space_diagonal=fit['null_space_diagonal'],predicted_p_s=predictions,
                               observed_contrasts_s=b,proposed_step=step).items():
            group[name] = value
        statistics = dict(iteration=k,loss_before_s=initial,loss_after_s=loss,beta=beta,
                          jacobian_s=jac_time,svd_s=svd_time,iteration_s=time.perf_counter()-started,
                          **resolution_stats(inversion,fit))
        group.attrs.update(statistics)
        history.append(statistics)
        attempts.extend(dict(iteration=k,beta=x,loss_s=y,status=z) for x,y,z in trial_rows)
        model = next_model
        if not beta:
            break
    archive.attrs['termination'] = stop
    archive.attrs['bounds_enforced'] = bounded
    archive.attrs['resolution_state'] = 'SVD of the last linearization before the update; pre-constraint for bounded fit'
    archive['model'] = model
    return model,history,attempts,fit['resolution_diagonal'],stop


def model_scopes(model,truth,diagonal,common):
    scopes = {'full':np.ones_like(model,dtype=bool),'common':common,'resolution_gt_0.1':diagonal>.1}
    return [dict(scope=scope,**errors(model,truth,mask)) for scope,mask in scopes.items()]


def scan(models,jacobians,sources,b,validation_sources,val_b):
    ref = models.reference
    residual = b-contrasts(models.predict('wave',ref,sources))
    loss = rms(residual)
    rows = []
    for method in METHODS:
        decomposition,_ = factor(contrasts(jacobians.get(method,ref,sources)))
        for cutoff in models.config['cutoff_scan']:
            for damping in models.config['damping_scan_km']:
                step,_ = update(decomposition,residual,cutoff,damping)
                solution,train,beta,_ = line_search(models,'wave',ref,sources,b,step,models.config['beta'],loss)
                validation = rms(val_b-contrasts(models.predict('wave',solution,validation_sources)))
                rows.append(dict(method=method,cutoff=cutoff,damping_km=damping,beta=beta,train_rmse_s=train,
                                 validation_rmse_s=validation))
    return rows
