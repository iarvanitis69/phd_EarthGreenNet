"""Small common-draw pilot using exact kernels at shared candidate locations."""
from itertools import product

import numpy as np

from .iterative_inversion import METHODS, invert
from .resolution_analysis import errors
from .svd_solver import contrasts


def candidate_draws(config, sources, radius):
    rng = np.random.default_rng(config['seed']+2211)
    counts = config['mc_candidates_per_event']
    if len(sources)!=len(counts):
        raise ValueError('candidate sizes must match the pilot sources')
    choices = []
    for source,count in zip(sources,counts):
        angles = rng.uniform(0,2*np.pi,count)
        offsets = np.c_[np.cos(angles),np.sin(angles)]
        offsets *= (rng.random(count)**.5*radius/1000)[:,None]
        choices.append(source+offsets)
    combinations = np.asarray(list(product(*(range(n) for n in counts))))
    subset = combinations[rng.choice(len(combinations),config['mc_draws'],replace=False)]
    draws = np.stack([points[subset[:,i]] for i,points in enumerate(choices)],axis=1)
    return choices,subset,draws


def monte_carlo(models,jacobians,nominal,observations,truth,radius,archive):
    choices,indices,draws = candidate_draws(models.config,nominal,radius)
    archive['source_draws_km'] = draws
    archive['candidate_indices'] = indices
    archive['observed_p_s'] = observations
    for i,points in enumerate(choices):
        archive[f'candidates_event_{i}_km'] = points
    rows, reuse, summaries = [], [], []
    results = {method: [] for method in METHODS}
    b = contrasts(observations)
    ref = models.reference
    # Compare nominal frozen kernels against exact recomputation at shifted
    # positions. The inversion uses the latter, shared only at identical points.
    for i,(source,points) in enumerate(zip(nominal,choices)):
        base = contrasts(jacobians.event('wave',ref,source)[None])
        for j,point in enumerate(points):
            current = contrasts(jacobians.event('wave',ref,point)[None])
            reuse.append(dict(radius_m=radius,event=i,candidate=j,
                              shift_m=1000*np.linalg.norm(point-source),
                              relative_frobenius=np.linalg.norm(current-base)/np.linalg.norm(current)))
        print(f'{radius} m: wave kernels ready for event {i+1}/{len(nominal)}',flush=True)
    for i,points in enumerate(draws):
        draw = archive.create_group(f'draw_{i}')
        for method in METHODS:
            model,history,_,_,stop = invert(models,jacobians,method,method,points,b,draw.create_group(method),
                                            iterations=1)
            results[method].append(model)
            rows.append(dict(radius_m=radius,method=method,draw=i,beta=history[-1]['beta'],
                             train_rmse_s=history[-1]['loss_after_s'],stop=stop,
                             **errors(model,truth,np.ones_like(truth,dtype=bool))))
    for method,samples in results.items():
        values = np.asarray(samples)
        mean,std = values.mean(axis=0),values.std(axis=0,ddof=1)
        low,high = np.percentile(values,[2.5,97.5],axis=0)
        covered = (truth>=low)&(truth<=high)
        group = archive.create_group(f'summary_{method}')
        variables = dict(models=values,mean=mean,std=std,relative_uncertainty=std/abs(mean),
                         bias=mean-truth,p025=low,p975=high,truth_in_empirical_interval=covered)
        for key,value in variables.items():
            group[key] = value
        summaries.append(dict(radius_m=radius,method=method,draws=len(values),
                              rms_voxel_std_s_per_km=np.sqrt(np.mean(std**2)),
                              rms_bias_s_per_km=np.sqrt(np.mean((mean-truth)**2)),
                              empirical_truth_coverage_fraction=covered.mean()))
    return rows,reuse,summaries
