"""Five small reproducible research experiments, before any real-data inversion.

Numerical agreement and state invariants are hard checks. Recovery errors are
reported, not replaced by an arbitrary hypocenter-accuracy acceptance rule.
Synthetic generation currently uses the same discretization (inverse crime),
so these experiments cannot establish real-data recovery or resolution.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
import hashlib
import json
import logging
from pathlib import Path
import time
import unittest
import resource
import numpy as np
import optuna
from scipy.spatial.distance import directed_hausdorff
from .data import Hypothesis
from .engine import candidate, GeometryNotSettled
from .eikonal import Eikonal
from .evaluation import metrics
from .rays import extract
from .search import search
from .state import ModelState
from .storage import save
from .tests.helpers import problem
from .visualization import plots
from .diagnostics import aggregate


def code_id() -> str:
    """Bind verification to this implementation and reused numerical helpers."""
    root = Path(__file__).parent
    files = sorted(p for p in root.rglob('*.py') if 'outputs' not in p.parts)
    files += [root.parent/'eikonal_inversion/solver.py',
              root.parent/'new_idea_eikonal/forward/ray_tracing.py',
              root.parent/'new_idea_eikonal/spacetime/search_bounds.py',
              root.parent/'new_idea_eikonal/spacetime/stopping.py']
    h = hashlib.sha256()
    for p in files:
        h.update(str(p.relative_to(root.parent)).encode()); h.update(p.read_bytes())
    return h.hexdigest()


def recovery(state, truth_a: np.ndarray) -> dict:
    g = state.grid
    from scipy.special import expit
    truth_s = g.minimum+(g.maximum-g.minimum)*expit(truth_a)
    return dict(a_relative_error=float(np.linalg.norm(state.a-truth_a)/max(np.linalg.norm(truth_a),1e-15)),
                slowness_relative_error=float(np.linalg.norm(state.slowness-truth_s)/np.linalg.norm(truth_s)),
                velocity_relative_error=float(np.linalg.norm(1/state.slowness-1/truth_s)/np.linalg.norm(1/truth_s)))


def synthetic_config(real_config) -> dict:
    config, _, _ = problem()
    config['config_id'] = real_config['config_id']
    config['voxel_averaging']=deepcopy(real_config['voxel_averaging'])
    config['spatial_smoothing']=deepcopy(real_config['spatial_smoothing'])
    config['seed'] = real_config['verification']['seed']
    config['search'].update(trials=real_config['verification']['synthetic_trials'],minimum_trials=1,
                            no_improvement_patience=12,ray_a_bounds=[-2.,2.],target_mse_s2=1e-9)
    config['processing']['max_geometry_passes'] = 12
    return config


def experiment_one(config, folder):
    """Known source and origin, one unknown ray scalar, without relocating it."""
    _, grid, event = problem()
    event=replace(event,id='one_event')
    event = replace(event, stations=event.stations[:1],receivers=event.receivers[:1],
                    observed=event.observed[:1],weights=np.ones(1))
    state = ModelState(grid,config); solver = Eikonal(grid,config['solver']); by_id={event.id:event}
    truth = candidate(state,event,event.reference,{'S1':-.6},by_id,solver,config)
    observed = solver.sample(truth.field,event.receivers)
    event = replace(event,observed=observed);by_id[event.id]=event
    before = metrics([solver.sample(solver.solve(state,event.reference.xyz),event.receivers)-observed])
    best = search(state,event,by_id,solver,config,folder/'search',relocate=False)
    best.transaction.commit();state.validate()
    truth_a=truth.transaction.overlay_a(np.arange(grid.reference.size)).reshape(grid.shape)
    report=dict(initial=before,final=metrics([best.hypothesis.t0+solver.sample(best.field,event.receivers)-observed]),
                true_a_ray=-.6,estimated_a_ray=best.parameters['S1'],recovery=recovery(state,truth_a),
                hypocenter_error_km=0.,origin_time_error_s=0.,inverse_crime=True,
                model_is_not_uniquely_identifiable_from_one_arrival=True,solver_stats=solver.stats)
    save(folder/'result.hd5',state,config,report,solver)
    plots(state,folder/'figures',initial=np.zeros(grid.shape),field=best.field,
          history=[dict(training_mse=before['mse']),dict(training_mse=report['final']['mse'],**report['recovery'])])
    report['passed']=bool(report['final']['mse'] < before['mse'])
    return report


def experiment_two(config, folder):
    """Two actual curved rays, shared means and replacement without extra votes."""
    _,grid,event=problem();event=replace(event,id='two_ray_event');state=ModelState(grid,config);solver=Eikonal(grid,config['solver'])
    # Generate a settled active-vote model, then treat its exact times as picks.
    truth=candidate(state,event,event.reference,{'S1':-.1,'S2':-.1},{event.id:event},solver,config)
    event=replace(event,observed=solver.sample(truth.field,event.receivers));by_id={event.id:event}
    best=search(state,event,by_id,solver,config,folder/'search',relocate=False)
    best.transaction.commit();state.validate()
    shared=[i for i,v in state.voxel_rays.items() if len(v)>1]
    if not shared:
        raise AssertionError('The two synthetic rays did not cross a common voxel')
    from .state import aggregates
    expected={i:aggregates(state.voxel_rays[i],state.voxel_lengths[i],state.mode)[3] for i in shared}
    np.testing.assert_allclose(state.a_data.ravel()[shared],[expected[i] for i in shared],rtol=0,atol=1e-14)
    old_n=state.N.copy()
    refreshed=candidate(state,event,event.reference,best.parameters,by_id,solver,config)
    refreshed.transaction.commit();state.validate()
    np.testing.assert_array_equal(state.N,old_n)
    initial=solver.sample(solver.solve(grid.reference,event.reference.xyz),event.receivers)-event.observed
    final=solver.sample(refreshed.field,event.receivers)-event.observed
    report=dict(shared_voxels=shared,active_rays=2,initial=metrics([initial]),final=metrics([final]),
                revised_parameters=best.parameters,unique_ray_count_preserved=True,
                passed=True,solver_stats=solver.stats)
    save(folder/'result.hd5',state,config,report,solver)
    plots(state,folder/'figures',initial=np.zeros(grid.shape),field=refreshed.field)
    return report


def experiment_three(config, folder):
    """Force a curved-ray change; replace Removed/Added/Common contributions."""
    _,grid,event=problem((10,10,4));state=ModelState(grid,config);solver=Eikonal(grid,config['solver'])
    source=np.array([.21,2.1,.8]);receivers=np.array([[5.75,2.1,.8]])
    event=replace(event,stations=('S1',),receivers=receivers,observed=np.zeros(1),weights=np.ones(1),
                  reference=Hypothesis(source,0.))
    first=solver.solve(state,source)
    old=extract(solver,first,event,event.reference,{'S1':.4},config['rays'],state)[0]
    slow=grid.reference.copy()
    mask=(grid.centers[...,0]>1.8)&(grid.centers[...,0]<4.2)&(grid.centers[...,1]>1.3)&(grid.centers[...,1]<2.8)
    slow[mask]=grid.maximum[mask]
    slow[~mask]=grid.minimum[~mask]
    second=solver.solve(slow,source,first)
    new=extract(solver,second,event,event.reference,{'S1':.7},config['rays'])[0]
    tx=state.transaction();tx.replace_ray(old);tx.commit()
    tx=state.transaction();tx.replace_ray(new);delta=tx.deltas[new.id];tx.commit();state.validate()
    if not delta['added'] or not delta['removed']:
        raise AssertionError('Synthetic obstacle failed to change traversed voxels')
    report=dict(added=sorted(delta['added']),removed=sorted(delta['removed']),common=sorted(delta['common']),
                changed_slowness_voxels=np.flatnonzero(slow.ravel()!=grid.reference.ravel()).tolist(),
                recomputed_nodes=int(second.recomputed.sum()),passed=True,
                note='Obstacle field tests geometry; vote bookkeeping is tested separately from this imposed field.')
    save(folder/'result.hd5',state,config,report,solver)
    plots(state,folder/'figures',ray_changes=(old,new,delta),field=second)
    return report


def experiment_four(config, folder):
    """Crossing sources/stations: fit, actual model errors and event-order effect."""
    _,grid,first=problem((5,5,4));solver=Eikonal(grid,config['solver'])
    from scipy.special import expit
    truth_a=-.7*np.exp(-np.sum((grid.centers-np.array([1.5,1.8,1.]))**2,axis=-1))
    truth_s=grid.minimum+(grid.maximum-grid.minimum)*expit(truth_a)
    events=[]
    for i,source in enumerate((np.array([.22,.35,.32]),np.array([2.7,.32,.4]))):
        truth=Hypothesis(source,.04*i)
        event=replace(first,id=f'multiple_{i}',reference=Hypothesis(source+[.015,.01,.01],truth.t0+.01))
        observed=truth.t0+solver.sample(solver.solve(truth_s,truth.xyz),event.receivers)
        events.append(replace(event,observed=observed))
    by_id={e.id:e for e in events};orders=[]
    for order,label in ((events,'forward'),(events[::-1],'reverse')):
        state=ModelState(grid,config);history=[];rejected=[]
        initial=[]
        for event in events:
            initial.append(event.reference.t0+solver.sample(solver.solve(state,event.reference.xyz),event.receivers)-event.observed)
        for j,event in enumerate(order):
            try:
                best=search(state,event,by_id,solver,config,folder/label/str(j))
                best.transaction.commit();state.validate()
                history.append(dict(training_mse=float(np.mean(list(best.losses.values()))),**recovery(state,truth_a)))
            except GeometryNotSettled as exc:
                rejected.append(dict(event=event.id,reason=str(exc)))
        residuals=[];source_errors=[];time_errors=[]
        for i,event in enumerate(events):
            h=state.hypotheses.get(event.id,event.reference)
            residuals.append(h.t0+solver.sample(solver.solve(state,h.xyz),event.receivers)-event.observed)
            source_errors.append(float(np.linalg.norm(h.xyz-(event.reference.xyz-[.015,.01,.01]))))
            time_errors.append(float(abs(h.t0-.04*i)))
        report=dict(order=[e.id for e in order],initial=metrics(initial),final=metrics(residuals),
                    recovery=recovery(state,truth_a),hypocenter_errors_km=source_errors,origin_time_errors_s=time_errors,
                    rejected_events=rejected,inverse_crime=True,active_rays=len(state.rays))
        save(folder/label/'result.hd5',state,config,report,solver)
        plots(state,folder/label/'figures',initial=np.zeros(grid.shape),history=history)
        orders.append(report)
    # Recovery and event-order dependence are findings, not identifiability claims.
    return dict(orders=orders,passed=all(r['active_rays']>0 for r in orders),
                note='Small stochastic research test, not evidence of unique 3-D recovery; no convergence guarantee.')


def experiment_five(config, folder):
    """Both signs of S change, mixed edits and moved source versus full FMM."""
    _,grid,event=problem((9,8,6));settings=dict(config['solver'],invalidation_fallback_fraction=1.)
    solver=Eikonal(grid,settings);base=grid.reference.copy();source=event.reference.xyz
    old=solver.solve(base,source);rows=[]
    analytic=np.linalg.norm(event.receivers-source,axis=1)*float(base.flat[0])
    numerical=solver.sample(old,event.receivers)
    homogeneous=dict(analytical_s=analytic.tolist(),numerical_s=numerical.tolist(),
                      max_relative_error=float(np.max(abs(numerical-analytic)/analytic)))
    for name in ('increase','decrease','mixed','moved_source'):
        slow=base.copy();x=source.copy()
        if name=='moved_source':
            x+=np.array([.1,.12,.08])
        else:
            slow[-2,-2,-2]*=1.15 if name!='decrease' else .85
            if name=='mixed':
                slow[-3,-2,-2]*=.9
        inc_timings=[];full_timings=[]
        for _ in range(5):
            key=hashlib.sha256(np.asarray(solver.cell_map@slow.ravel()).reshape(solver.shape).tobytes()+x.tobytes()).hexdigest()
            solver.cache.pop(key,None)
            start=time.perf_counter();inc=solver.solve(slow,x,old);inc_timings.append(time.perf_counter()-start)
            start=time.perf_counter();full=solver.solve(slow,x,force_full=True);full_timings.append(time.perf_counter()-start)
        inc_time=float(np.median(inc_timings));full_time=float(np.median(full_timings))
        ti=solver.sample(inc,event.receivers);tf=solver.sample(full,event.receivers)
        h=Hypothesis(x,0.)
        ri=extract(solver,inc,event,h,{'S1':0.,'S2':0.},config['rays'])
        rf=extract(solver,full,event,h,{'S1':0.,'S2':0.},config['rays'])
        geometry=max(max(directed_hausdorff(a.path,b.path)[0],directed_hausdorff(b.path,a.path)[0]) for a,b in zip(ri,rf))
        row=dict(case=name,mode=inc.mode,fallback_reason=inc.reason,
                 max_field_difference_s=float(np.max(abs(inc.times-full.times))),
                 max_receiver_difference_s=float(np.max(abs(ti-tf))),ray_hausdorff_km=float(geometry),
                 recomputed_nodes=int(inc.recomputed.sum()),nodes=int(inc.times.size),
                 reused_percent=float(100*(1-inc.recomputed.mean())),incremental_wall_s=inc_time,
                 full_wall_s=full_time,speedup=full_time/inc_time)
        row['timing_repetitions']=5
        row['incremental_speedup']=row['speedup'] if inc.mode=='incremental' else None
        row['passed']=bool(row['max_field_difference_s']<=config['verification']['field_atol_s'] and geometry<1e-7)
        rows.append(row)
    state=ModelState(grid,config)
    plots(state,folder/'figures',field=inc)
    return dict(cases=rows,homogeneous=homogeneous,
                passed=all(r['passed'] for r in rows) and homogeneous['max_relative_error']<=config['verification']['homogeneous_relative_tolerance'],
                solver_stats=solver.stats,
                note='Timing includes dependency scans/residual checks; reused nodes do not guarantee speedup.')


def verify(config: dict, folder: Path) -> dict:
    """Execute unit invariants and all experiments, and write a versioned gate."""
    folder.mkdir(parents=True,exist_ok=True)
    start=time.perf_counter()
    suite=unittest.defaultTestLoader.discover(str(Path(__file__).with_name('tests')),
                                             top_level_dir=str(Path(__file__).resolve().parents[1]))
    with (folder/'tests.txt').open('w') as stream:
        result=unittest.TextTestRunner(stream=stream,verbosity=2).run(suite)
    report=dict(config_id=config['config_id'],code_id=code_id(),unit_tests=result.testsRun,
                unit_tests_passed=result.wasSuccessful(),experiments={},real_inversion_executed=False)
    c=synthetic_config(config);c['verification']=config['verification']
    for i,fn in enumerate((experiment_one,experiment_two,experiment_three,experiment_four,experiment_five),1):
        target=folder/f'experiment_{i}';target.mkdir(parents=True,exist_ok=True)
        logging.info('Synthetic experiment %d/5: %s',i,fn.__doc__)
        try:
            item=fn(deepcopy(c),target)
        except Exception as exc:
            logging.exception('Synthetic experiment %d failed',i)
            item=dict(passed=False,error=f'{type(exc).__name__}: {exc}')
        report['experiments'][str(i)]=item
        item['trial_diagnostics']=aggregate(target)
        (target/'report.json').write_text(json.dumps(item,indent=2,allow_nan=False))
    report['passed']=bool(result.wasSuccessful() and all(v['passed'] for v in report['experiments'].values()))
    report['wall_s']=time.perf_counter()-start
    report['peak_ram_mb']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024
    report['numerical_checks_passed']=report['passed']
    orders=report['experiments'].get('4',{}).get('orders',[])
    report['multievent_recovery_demonstrated']=bool(orders and all(
        r['final']['mse']<r['initial']['mse'] and r['recovery']['a_relative_error']<1 for r in orders))
    report['research_interpretation']='Numerical consistency is distinct from convergence and 3-D recovery; see experiment 4.'
    report['trial_diagnostics']=aggregate(folder)
    report['limitations']=[
        'Same-grid synthetic generation is an inverse crime; resolution is not established.',
        'One source/receiver does not identify source, origin and 3-D model jointly.',
        'Ray-membership averaging can cycle; unstable trials are rejected without committing.',
        'Moved sources deliberately use full FMM; dynamic repair currently runs on CPU.',
        'Dynamic repair scans dependencies and checks all residuals; speedup is measured, not assumed.']
    (folder/'verification.json').write_text(json.dumps(report,indent=2,allow_nan=False))
    return report


def require_verified(folder: Path, config: dict) -> dict:
    """Do not unlock real inversion until the saved synthetic checks pass."""
    path=folder/'synthetic_tests/verification.json'
    if not path.exists():
        raise RuntimeError('Run --stage verify first in this run folder')
    report=json.loads(path.read_text())
    if not report.get('passed') or report.get('config_id')!=config['config_id'] or report.get('code_id')!=code_id():
        raise RuntimeError('Verification missing, failed or belongs to different code/configuration; real inversion blocked')
    return report
