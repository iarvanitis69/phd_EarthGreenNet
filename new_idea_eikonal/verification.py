"""Numerical reports and small synthetic recovery; real runs require passed gates."""
from __future__ import annotations
from copy import deepcopy
from datetime import timedelta
from pathlib import Path
import tempfile
import time
import numpy as np
from eikonal_inversion.data import Grid
from .data.loader import Event
from .spacetime.hypoinverse import Hypothesis, utc
from .forward.eikonal import Forward
from .model.grid import load_model
from .model.slowness import fields, from_slowness
from .loss.total_loss import Objective
from .optimizers.common import optimize
from .gradients.ray_sensitivity import ray_matrix
from .spacetime.optuna_search import search
from .spacetime.search_bounds import build_region
from .training.checkpoint import atomic_json
from .evaluation.metrics import evaluate


def synthetic_acceptance(a,slowness,grid,hypothesis,region,initial_metrics,final_metrics):
    """Check admissibility, never closeness to a synthetic ground-truth source.

    Search bounds are defined by the YAML/reference event, not by truth-error
    cutoffs. Recovery errors remain reported independently of these checks.
    Solver/adjoint failures still raise and numerical_checks remains mandatory.
    """
    checks=dict(
        finite_model=bool(np.isfinite(a).all() and np.isfinite(slowness).all()),
        slowness_within_physical_bounds=bool((slowness>=grid.minimum).all() and (slowness<=grid.maximum).all()),
        source_within_configured_search_region=bool(region.contains(hypothesis)),
        finite_metrics=bool(all(np.isfinite(metrics[key]) for metrics in (initial_metrics,final_metrics)
                               for key in ('data','spatial','prior','total'))))
    return dict(passed=all(checks.values()),checks=checks,recovery_is_diagnostic=True)

def small_problem(config,generation_refinement=None,*,event_count=3):
    """Small isolated fixture for numerical checks and unit tests."""
    shape=(3,3,3);spacing=np.array([.6,.7,.5]);origin=np.zeros(3)
    centers=np.stack(np.meshgrid(*[(np.arange(n)+.5)*h for n,h in zip(shape,spacing)],indexing='ij'),axis=-1)
    ref=np.full(shape,.2);low,high=config['velocity_bounds']
    grid=Grid(centers,origin,spacing,1.5-centers[...,2],ref,ref/high,ref/low)
    return synthetic_problem(grid,config,generation_refinement,event_count=event_count)


def synthetic_problem(grid,config,generation_refinement=None,*,event_count):
    """Generate arrivals and a smooth known anomaly on the supplied grid."""
    fixture_extent=np.array([1.8,2.1,1.5])
    scale=np.array(grid.shape)*grid.spacing/fixture_extent
    fixture_centers=(grid.centers-grid.origin)/scale
    reference_a=from_slowness(grid.reference,grid)
    anomaly=.35*np.exp(-np.sum((fixture_centers-[.9,1.05,.75])**2,axis=-1)/.4)
    true_a=reference_a+anomaly
    s,_=fields(true_a,grid);cfg=deepcopy(config)
    if generation_refinement is not None:cfg['solver']['refinement']=generation_refinement
    generator=Forward(grid,cfg);rng=np.random.default_rng(config['seed'])
    receivers=grid.origin+scale*rng.uniform([.05,.05,1.3],[1.75,2.05,1.48],size=(16,3))
    events=[];truth={}
    source_positions=([.27,.39,.22],[1.32,1.53,.32],[.55,1.51,.27])
    for k,xyz in enumerate(source_positions[:event_count]):
        xyz=grid.origin+scale*np.asarray(xyz)
        reference_time=utc('2000-01-01T00:00:00Z')+timedelta(seconds=-1.48-.1*k)
        h=Hypothesis(np.array(xyz),-.02)
        reference=Hypothesis(h.xyz+[.03,-.02,.01],0.)
        times,_=generator.times(s,h.xyz,receivers)
        eid=f'synthetic_{k}'
        events.append(Event(eid,tuple(f'S{i:02d}' for i in range(len(receivers))),receivers.copy(),
                            h.t0+times,np.ones(len(receivers)),reference,reference_time.isoformat(),dict(synthetic=True)))
        truth[eid]=h
    return grid,events,true_a,truth

def numerical_checks(config):
    """Analytic homogeneous convergence, adjoint/JVP FD and ray approximation checks."""
    grid,events,_,truth=small_problem(config);event=events[0];forward=Forward(grid,config)
    a=np.full(grid.shape,.13);objective=Objective(forward,[(event,event.reference,1.)],config)
    f,g,_=objective.evaluate(a);rng=np.random.default_rng(config['seed'])
    direction=rng.normal(size=grid.shape);direction/=np.linalg.norm(direction)
    probes=[('direction',direction)]
    for index in np.argsort(np.abs(g))[-3:]:
        v=np.zeros(a.size);v[index]=1;probes.append((f'voxel_{index}',v.reshape(grid.shape)))
    checks=[]
    for label,v in probes:
        exact=float(g@v.ravel());attempts=[]
        for epsilon in (1e-3,1e-4,1e-5):
            plus=objective.evaluate(a+epsilon*v,False)[0];minus=objective.evaluate(a-epsilon*v,False)[0]
            fd=(plus-minus)/(2*epsilon)
            attempts.append(dict(epsilon=epsilon,adjoint=exact,finite_difference=fd,
                error=abs(exact-fd),passed=bool(np.isclose(exact,fd,rtol=config['verification']['gradient_rtol'],atol=config['verification']['gradient_atol']))))
        checks.append(dict(probe=label,attempts=attempts,passed=all(r['passed'] for r in attempts)))
    r,J,_=objective.linearize(a);v=rng.normal(size=a.size);w=rng.normal(size=len(r))
    transpose_error=float(abs(w@J.matvec(v)-v@J.rmatvec(w)))
    plus=objective.linearize(a+1e-5*v.reshape(a.shape))[0];minus=objective.linearize(a-1e-5*v.reshape(a.shape))[0]
    jvp_error=float(np.linalg.norm(J.matvec(v)-(plus-minus)/2e-5))
    homogeneous=[]
    for refinement in (1,2,4):
        cfg=deepcopy(config);cfg['solver']['refinement']=refinement
        solver=Forward(grid,cfg);s=np.full(grid.shape,.2)
        values,_=solver.times(s,truth[event.id].xyz,event.receivers)
        exact=np.linalg.norm(event.receivers-truth[event.id].xyz,axis=1)*.2
        homogeneous.append(dict(refinement=refinement,RMSE_s=float(np.sqrt(np.mean((values-exact)**2))),
                                relative_RMSE=float(np.linalg.norm(values-exact)/np.linalg.norm(exact))))
    s,_=fields(a,grid);values,tape=forward.times(s,event.reference.xyz,event.receivers)
    L,paths=ray_matrix(forward,tape,event,event.reference,config['rays'])
    ray_times=L@s.ravel();ray_error=float(np.linalg.norm(ray_times-values)/np.linalg.norm(values))
    # Uniform S scaling has an exact derivative even when paths vary. General
    # ray-cell sensitivities are approximate and must not be called an exact J.
    ray_gradient_checks=[]
    for k in range(3):
        delta_s=rng.normal(size=grid.shape)*.01
        epsilon=1e-4
        plus,_=forward.times(s+epsilon*delta_s,event.reference.xyz,event.receivers)
        minus,_=forward.times(s-epsilon*delta_s,event.reference.xyz,event.receivers)
        fd=(plus-minus)/(2*epsilon);approx=L@delta_s.ravel()
        relative=float(np.linalg.norm(approx-fd)/max(np.linalg.norm(fd),1e-15))
        ray_gradient_checks.append(dict(direction=k,relative_error=relative,
            passed=relative<=config['verification']['ray_derivative_rtol']))
    ray_derivatives_pass=all(v['passed'] for v in ray_gradient_checks)
    passed=(all(v['passed'] for v in checks) and transpose_error<1e-9 and jvp_error<1e-7
            and homogeneous[-1]['relative_RMSE']<config['verification']['homogeneous_rtol']
            and homogeneous[-1]['RMSE_s']<homogeneous[0]['RMSE_s']
            and ray_error<config['verification']['ray_time_rtol']
            and (config['lsqr']['sensitivity']=='discrete' or ray_derivatives_pass))
    return dict(passed=bool(passed),adjoint_checks=checks,jvp_FD_error=jvp_error,
                transpose_identity_error=transpose_error,homogeneous=homogeneous,ray_time_relative_error=ray_error,
                ray_lengths_km=[float(np.linalg.norm(np.diff(p,axis=0),axis=1).sum()) for p in paths],
                ray_derivative_checks=ray_gradient_checks,ray_mode_verified=ray_derivatives_pass,
                default_LSQR_sensitivity=config['lsqr']['sensitivity'],
                limitation='First-order finite-grid accuracy is separate from exact differentiation. A failed geometric ray J does not substitute for the verified discrete Jacobian; ray mode is blocked when it fails.')

def synthetic_check(config,method,output):
    """Search one synthetic event, using its known model only for evaluation."""
    cfg=deepcopy(config);cfg['search']['trials']=config['verification']['synthetic_trials']
    cfg['search']['startup_trials']=min(cfg['search']['startup_trials'],max(1,cfg['search']['trials']//3))
    if 'synthetic_target_loss' in config['verification']:
        cfg['search']['target_loss']=config['verification']['synthetic_target_loss']
    cfg['optimizer']['max_iterations']=config['verification']['synthetic_iterations']
    cfg['search']['fixed_candidates_json']=None
    preprocessing=Path(config['preprocessing'])
    grid=load_model(preprocessing,cfg)
    grid,events,true_a,truth=synthetic_problem(grid,cfg,event_count=1)
    event,=events
    forward=Forward(grid,cfg)
    initial=np.zeros(grid.shape)
    before=evaluate(forward,initial,events,{},cfg)
    output.mkdir(parents=True,exist_ok=True)
    base,h,trial=search(output/event.id,event,initial,{}, {event.id:event},forward,method,cfg)
    selected={event.id:h}
    after=evaluate(forward,base,events,selected,cfg)
    true_s,_=fields(true_a,grid);final_s,_=fields(base,grid);initial_s,_=fields(np.zeros(grid.shape),grid)
    model_error=float(np.linalg.norm(final_s-true_s)/np.linalg.norm(true_s))
    initial_model_error=float(np.linalg.norm(initial_s-true_s)/np.linalg.norm(true_s))
    sources=[dict(event=e.id,location_error_km=float(np.linalg.norm(selected[e.id].xyz-truth[e.id].xyz)),
                  origin_error_s=selected[e.id].t0-truth[e.id].t0,
                  initial_location_error_km=float(np.linalg.norm(e.reference.xyz-truth[e.id].xyz)),
                  initial_origin_error_s=e.reference.t0-truth[e.id].t0) for e in events]
    # Separate finer-grid/noisy generation diagnostic: never present same-grid
    # operator recovery as evidence that discretization or uniqueness is solved.
    finer=deepcopy(cfg);finer['solver']['refinement']=max(2,cfg['solver']['refinement']*2)
    generator=Forward(grid,finer);fine_losses=[]
    noise=np.random.default_rng(cfg['seed']).normal(0,.001,size=sum(len(e.stations) for e in events));offset=0
    for e in events:
        tau,_=generator.times(true_s,truth[e.id].xyz,e.receivers)
        observed=truth[e.id].t0+tau+noise[offset:offset+len(e.stations)];offset+=len(e.stations)
        predicted,_=forward.times(final_s,selected[e.id].xyz,e.receivers)
        fine_losses.append(float(np.mean((selected[e.id].t0+predicted-observed)**2)))
    acceptance=synthetic_acceptance(base,final_s,grid,h,build_region(forward,event,cfg),before,after)
    report=dict(passed=acceptance['passed'],acceptance=acceptance,method=method,initial=before,final=after,source_recovery=sources,
                data_loss_reduced=bool(after['data']<before['data']),
                recorded_hypothesis=dict(event=event.id,**trial['recorded_hypothesis']),
                selected_hypothesis=dict(event=event.id,**trial['selected_hypothesis'],
                                         reference_origin_utc=event.anchor_utc,
                                         origin_shift_ms=trial['origin_shift_ms'],
                                         loss=trial['score'],search=trial['study_effort']),
                physical_model_recovery_demonstrated=bool(model_error<initial_model_error),
                final_slowness_relative_error=model_error,
                initial_slowness_relative_error=initial_model_error,
                solves=forward.solves,inversion_shape=grid.shape,
                voxel_source=str((preprocessing/'voxel_info.hd5').resolve()),generation_refinement=cfg['solver']['refinement'],
                same_grid_recovery_inverse_crime=True,
                independent_finer_grid_noisy_evaluation_MSE_s2=float(np.mean(fine_losses)),
                noise_sigma_s=.001,
                limitation='Joint spacetime/voxel inversion is nonunique. Recovery errors against the known truth are diagnostics, not stopping thresholds. Acceptance means numerical admissibility within configured search/physical bounds, not successful truth recovery. The finer-grid diagnostic is evaluation, not a claim of independent-grid recovery.')
    atomic_json(output/'report.json',report)
    np.savez_compressed(output/'fields.npz',initial_a=np.zeros(grid.shape),final_a=base,true_a=true_a,
                        final_slowness=final_s,true_slowness=true_s,voxel_centers_km=grid.centers)
    return report
