"""TPE over one common event spacetime and separate per-station ray parameters."""
from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
import pickle
import numpy as np
import optuna
from new_idea_eikonal.spacetime.search_bounds import SearchRegion, build_region
from new_idea_eikonal.spacetime.stopping import TrialStopping
from .engine import Candidate, candidate, GeometryNotSettled, mse
from .data import Hypothesis
from .diagnostics import save_search
from .rays import approximate_time


def bounds(solver, event, config: dict) -> SearchRegion:
    """Original region is fixed from saved preprocessing estimates, never drifted."""
    from types import SimpleNamespace
    return build_region(SimpleNamespace(grid=solver.grid), event, config)


def narrowed(original: SearchRegion, previous: Hypothesis, config: dict,grid=None) -> SearchRegion:
    """Intersect a warm-search box with the ORIGINAL admissible sphere."""
    s = config['search']
    reach = (np.asarray(s['local_spatial_voxel_fractions'])*grid.spacing if grid is not None
             else original.radius*s['revisit_spatial_fraction'])
    half_time = (s['local_time_half_width_s'] if grid is not None else
                 (original.time_upper-original.time_lower)*.5*s['revisit_time_fraction'])
    # Keep sphere centre unchanged so conditional TPE draws never leave it.
    return SearchRegion(original.center.copy(), original.radius,
                        np.maximum(original.lower, previous.xyz-reach),
                        np.minimum(original.upper, previous.xyz+reach),
                        max(original.time_lower, previous.t0-half_time),
                        min(original.time_upper, previous.t0+half_time))


def suggest(trial, region: SearchRegion) -> Hypothesis:
    """Conditional intervals account for a narrow box not centred on the sphere.

    Reserve the minimum required squared displacement for subsequent axes;
    otherwise an X draw can leave an empty Y or Z intersection.
    """
    xyz = []; remaining = region.radius**2
    nearest = np.clip(region.center, region.lower, region.upper)-region.center
    for axis, key in enumerate(('X', 'Y', 'Z')):
        reach = np.sqrt(max(0., remaining-float(nearest[axis+1:] @ nearest[axis+1:])))
        lo = max(region.lower[axis], region.center[axis]-reach)
        hi = min(region.upper[axis], region.center[axis]+reach)
        if hi < lo-1e-10:
            raise ValueError('Empty sphere/box intersection')
        value = trial.suggest_float(key, float(lo), float(max(lo, hi)))
        xyz.append(value); remaining -= (value-region.center[axis])**2
    result = Hypothesis(np.asarray(xyz), trial.suggest_float('t0', region.time_lower, region.time_upper))
    if not region.contains(result):
        raise ValueError('Candidate escaped original search limits')
    return result


def search(state, event, by_id, solver, config: dict, folder: Path, *, relocate: bool = True,
           fixed_hypothesis=None, fixed_parameters=None, adjust_rays: bool = True):
    """Persistent studies bind to an immutable base hash; rejected trials cannot leak.

    Earlier best estimates are enqueued first. Narrow warm searches expand only
    back to the original admissible region. Completed trials are never repeated.
    """
    folder.mkdir(parents=True, exist_ok=True)
    s = config['search']
    previous = state.hypotheses.get(event.id, event.reference)
    if fixed_hypothesis is not None:
        previous = fixed_hypothesis
    old_params = {sid: state.rays[event.id, sid].contribution if (event.id, sid) in state.rays else 0.
                  for sid in event.stations}
    if fixed_parameters:
        old_params.update(fixed_parameters)
    original = bounds(solver, event, config)
    warm = event.id in state.hypotheses
    regions = [narrowed(original,previous,config,solver.grid),original] if warm else [original]
    if not s['expand_if_above_target']:
        regions = regions[:1]
    context = hashlib.sha256(state.a.tobytes()+state.a_data.tobytes()+state.ever_traversed.tobytes()+state.N.tobytes()+state.A.tobytes()+
                             json.dumps({eid: [h.xyz.tolist(), h.t0] for eid, h in state.hypotheses.items()}, sort_keys=True).encode()+
                             json.dumps(old_params, sort_keys=True).encode()+str(relocate).encode()+
                             str(adjust_rays).encode()+previous.xyz.tobytes()+str(previous.t0).encode()+
                             config['config_id'].encode()+
                             json.dumps([(rid, ray.contribution, sorted(ray.lengths.items()))
                                         for rid, ray in sorted(state.rays.items())]).encode()).hexdigest()
    manifest = folder/'context.json'
    if manifest.exists() and json.loads(manifest.read_text())['hash'] != context:
        raise RuntimeError('Study base changed: use the matching checkpoint or a new search folder')
    manifest.write_text(json.dumps(dict(hash=context, event=event.id, config_id=config['config_id'])))
    best = None; spent = 0; studies=[]
    grid_id=hashlib.sha256(state.grid.centers.tobytes()+state.grid.spacing.tobytes()).hexdigest()
    for phase, region in enumerate(regions):
        sampler_path = folder/f'sampler_{phase}.pickle'
        if sampler_path.exists():
            sampler = pickle.loads(sampler_path.read_bytes())
        else:
            sampler = optuna.samplers.TPESampler(seed=config['seed']+phase, n_startup_trials=s['startup_trials'])
        study = optuna.create_study(study_name=f'phase_{phase}', storage=f'sqlite:///{folder / "study.sqlite3"}',
                                    sampler=sampler, direction='minimize', load_if_exists=True)
        studies.append(study)
        if not study.trials:
            initial = dict(zip(('X', 'Y', 'Z'), previous.xyz)); initial['t0'] = previous.t0
            initial.update({f'a_{i}': old_params[sid] for i, sid in enumerate(event.stations)})
            study.enqueue_trial(initial)
            if warm and relocate:
                # First evaluate the saved optimum unchanged. Then use the
                # frozen curved-ray dT estimate to propose a corrected common
                # origin; every objective still solves the updated Eikonal.
                tx=state.transaction()
                tau=np.array([approximate_time(state.rays[event.id,sid],state,tx) for sid in event.stations])
                corrected=dict(initial)
                corrected['t0']=float(np.clip(np.mean(event.observed-tau),region.time_lower,region.time_upper))
                if corrected['t0']!=initial['t0']:
                    study.enqueue_trial(corrected)
        # Recover an interrupted RUNNING trial as WAITING with exactly its drawn
        # parameters. It never altered the committed field.
        for t in study.get_trials(deepcopy=False, states=(optuna.trial.TrialState.RUNNING,)):
            study.tell(t.number, state=optuna.trial.TrialState.FAIL)
            study.enqueue_trial(t.params)
        maximum=s['local_trials'] if warm else s['trials']
        phase_budget = (max(1,maximum//2) if len(regions)>1 and phase==0 else maximum-spent)
        if phase_budget <= 0:
            break
        stop = TrialStopping(phase_budget,min(s['minimum_trials'],phase_budget),
                             s['local_no_improvement_patience'] if warm else s['no_improvement_patience'],
                             s['minimum_relative_loss_improvement'], target_loss=s['target_mse_s2'])
        for t in study.get_trials(states=(optuna.trial.TrialState.COMPLETE,)):
            stop.observe(t.value)

        def decode(t):
            h = suggest(t, region) if relocate else previous.copied()
            parameters = {}
            for i, sid in enumerate(event.stations):
                lo, hi = s['ray_a_bounds']
                parameters[sid] = (old_params[sid] if not adjust_rays else
                                   float(fixed_parameters[sid]) if fixed_parameters and sid in fixed_parameters
                                   else t.suggest_float(f'a_{i}', lo, hi))
            return h, parameters

        def evaluate(h, params):
            if adjust_rays:
                return candidate(state, event, h, params, by_id, solver, config)
            field = solver.solve(state, h.xyz)
            loss = mse(event, h, field, solver)
            return Candidate(state.transaction(), h.copied(), params, loss, {event.id: loss}, field, 0, {})

        def objective(t):
            h, params = decode(t)
            try:
                result = evaluate(h, params)
            except GeometryNotSettled as exc:
                t.set_user_attr('rejection_reason', str(exc))
                t.set_user_attr('rejection_diagnostics',exc.diagnostics)
                raise optuna.TrialPruned(str(exc))
            t.set_user_attr('losses', result.losses)
            t.set_user_attr('geometry_passes', result.geometry_passes)
            t.set_user_attr('approximate_times_s', result.approximate_times)
            t.set_user_attr('changed_voxels',result.transaction.changed_cells().tolist())
            t.set_user_attr('inner_trace',result.inner_trace)
            t.set_user_attr('numerical_residuals',result.numerical_residuals)
            logging.info('event=%s phase=%d trial=%d score=%.8g event_mse=%.8g rays=%s',
                         event.id, phase, t.number, result.score, result.losses[event.id], result.parameters)
            return result.score

        def callback(study, trial):
            if trial.state == optuna.trial.TrialState.COMPLETE:
                stop.observe(trial.value)
            temporary = sampler_path.with_suffix('.tmp')
            temporary.write_bytes(pickle.dumps(study.sampler)); temporary.replace(sampler_path)
            save_search(folder,event.id,studies,adjust_rays=adjust_rays,grid_id=grid_id)
            if stop.reason is not None:
                study.stop()

        attempts = len([t for t in study.trials if t.state != optuna.trial.TrialState.WAITING])
        if stop.reason is None and attempts < phase_budget:
            try:
                study.optimize(objective, n_trials=phase_budget-attempts, callbacks=[callback])
            finally:
                save_search(folder,event.id,studies,adjust_rays=adjust_rays,grid_id=grid_id)
        spent += len([t for t in study.trials if t.state != optuna.trial.TrialState.WAITING])
        completed = study.get_trials(states=(optuna.trial.TrialState.COMPLETE,))
        if completed:
            winner = study.best_trial
            h, params = decode(optuna.trial.FixedTrial(winner.params))
            result = evaluate(h, params)
            if best is None or result.score < best.score:
                best = result
            if s['target_mse_s2'] is not None and best.score <= s['target_mse_s2']:
                break
    report=save_search(folder,event.id,studies,adjust_rays=adjust_rays,grid_id=grid_id)
    if best is None:
        raise GeometryNotSettled('No trial produced settled ray contributions; state remains unchanged',report)
    return best
