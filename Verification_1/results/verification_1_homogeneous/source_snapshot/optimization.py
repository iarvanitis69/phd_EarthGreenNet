"""Optuna profile inversion of ONE speed, with independent constrained sources.

No synthetic truth, true velocity, or noise realization is accepted by any
objective. Inner Optuna proposals are explicitly polished with SLSQP using
analytic observation derivatives and the original spherical constraints.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import pickle
import time
import warnings

import h5py
import numpy as np
import optuna
from scipy.optimize import minimize

from .data import Problem, arrivals
from .geometry import Region


@dataclass
class EventFit:
    hypothesis: np.ndarray
    loss: float
    inner_proposals: np.ndarray
    inner_solutions: np.ndarray
    inner_losses: np.ndarray
    optimizer_success: np.ndarray
    evaluations: int
    bounded_step_warnings: int


def residual_and_jacobian(h: np.ndarray, stations: np.ndarray, observed: np.ndarray,
                          velocity: float) -> tuple[np.ndarray, np.ndarray]:
    """Arrival residuals and analytic derivatives wrt X, Y, Z, t0."""
    delta = h[:3] - stations
    distance = np.linalg.norm(delta, axis=1)
    residual = h[3] + distance / velocity - observed
    jacobian = np.column_stack((delta / np.maximum(distance[:, None], 1e-14) / velocity,
                                np.ones(len(stations))))
    return residual, jacobian


def observed_seed(stations: np.ndarray, observed: np.ndarray, velocity: float,
                  initial: np.ndarray) -> np.ndarray:
    """Algebraic multilateration seed from stations and noisy arrivals ONLY.

    Subtract squared range equations for station zero. Centering times at the
    initial origin avoids squaring large common UTC/relative epoch offsets.
    This is just an initial proposal, not the nonlinear objective or final fit.
    """
    t = observed - initial[3]
    matrix = np.column_stack((-2 * (stations[1:] - stations[0]), 2 * velocity**2 * (t[1:] - t[0])))
    rhs = velocity**2 * (t[1:]**2 - t[0]**2) - (np.sum(stations[1:]**2, axis=1) - stations[0] @ stations[0])
    guess = np.linalg.lstsq(matrix, rhs, rcond=None)[0]
    guess[3] += initial[3]
    if np.ptp(stations[:, 2]) < 1e-12:
        # Surface stations determine X/Y/t0 from differences of squared ranges;
        # recover the below-surface Z branch from an original range equation.
        vertical_squared = (velocity * (observed[0] - guess[3]))**2 - np.sum((guess[:2] - stations[0, :2])**2)
        guess[2] = stations[0, 2] - np.sqrt(max(0., vertical_squared))
    return guess


def project_seed(h: np.ndarray, region: Region) -> np.ndarray:
    """Explicitly project a proposed initializer, never expand the admissible set."""
    xyz = np.clip(h[:3], region.lower, region.upper)
    offset = xyz - region.center
    if np.linalg.norm(offset) >= region.radius * (1 - 1e-12):
        xyz = region.center + offset * region.radius * (1 - 1e-12) / np.linalg.norm(offset)
    result = np.r_[xyz, np.clip(h[3], region.time_lower, region.time_upper)]
    if not region.contains(result):
        raise ValueError('Could not construct a feasible observation-derived initializer')
    return result


def polish(initial: np.ndarray, stations: np.ndarray, observed: np.ndarray, velocity: float,
           region: Region, settings: dict) -> tuple[np.ndarray, float, bool, int, int]:
    """Constrained nonlinear SSE minimization, scaled around the initial catalog."""
    middle = .5 * (region.time_lower + region.time_upper)
    offset = np.r_[region.center, middle]
    scale = np.r_[np.full(3, region.radius), .5 * (region.time_upper - region.time_lower)]
    # Subtract the SAME known temporal anchor from predictions and observations.
    # This leaves residuals unchanged and avoids cancellation of large epochs.
    local_observed = observed - middle

    def value_jac(q: np.ndarray) -> tuple[float, np.ndarray]:
        # SLSQP may probe beyond its nonlinear constraint while constructing a
        # step. Project those probes before ANY physical forward calculation.
        # On the feasible set this is exactly the original objective/gradient.
        mapped = q.copy(); chain = np.eye(4)
        length = np.linalg.norm(q[:3])
        if length > 1:
            mapped[:3] /= length
            chain[:3, :3] = np.eye(3) / length - np.outer(q[:3], q[:3]) / length**3
        local_h = np.r_[region.center + scale[:3] * mapped[:3], scale[3] * mapped[3]]
        residual, jac = residual_and_jacobian(local_h, stations, local_observed, velocity)
        return float(residual @ residual), chain.T @ (2 * (jac * scale).T @ residual)

    limits = list(zip((np.r_[region.lower, region.time_lower] - offset) / scale,
                      (np.r_[region.upper, region.time_upper] - offset) / scale))
    constraint = dict(type='ineq', fun=lambda q: 1. - q[:3] @ q[:3],
                      jac=lambda q: np.r_[-2 * q[:3], 0.])
    q0 = (initial - offset) / scale
    with warnings.catch_warnings(record=True) as caught:
        warnings.filterwarnings('always', category=RuntimeWarning, module=r'scipy\.optimize\._slsqp_py')
        fit = minimize(value_jac, q0, jac=True, method='SLSQP', bounds=limits, constraints=constraint,
                       options=dict(maxiter=settings['local_max_iterations'], ftol=settings['local_ftol']))
    proposed = offset + scale * fit.x
    # An unsuccessful optimizer never displaces a better feasible starting point.
    candidates = [initial]
    if region.contains(proposed, atol=1e-8):
        # Numerical projection only repairs floating-point constraint violations.
        candidates.append(project_seed(proposed, region))
    losses = [float(np.sum((arrivals(h, stations, velocity)[0] - observed)**2)) for h in candidates]
    best = int(np.argmin(losses))
    return candidates[best], losses[best], bool(fit.success), int(fit.nfev), len(caught)


def fit_event(problem: Problem, index: int, velocity: float, settings: dict) -> EventFit:
    """Independent inner Optuna study; no solution is inherited from another V/event."""
    region, initial = problem.regions[index], problem.initial[index]
    sampler = optuna.samplers.TPESampler(seed=settings['seed'] + index,
                                        n_startup_trials=settings['inner_startup_trials'])
    study = optuna.create_study(sampler=sampler, direction='minimize')
    proposed, solutions, losses, successes = [], [], [], []
    evaluations = 0; bounded_warnings = 0
    observed = problem.observed[index]
    seed = project_seed(observed_seed(problem.stations, observed, velocity, initial), region)
    for h in (initial, seed):
        study.enqueue_trial(dict(zip(('X', 'Y', 'Z', 't0'), map(float, h))))

    def objective(trial: optuna.Trial) -> float:
        nonlocal evaluations, bounded_warnings
        xyz = []
        remaining = region.radius**2
        for axis, key in enumerate(('X', 'Y', 'Z')):
            reach = np.sqrt(max(0., remaining))
            low = max(region.lower[axis], region.center[axis] - reach)
            high = min(region.upper[axis], region.center[axis] + reach)
            xyz.append(trial.suggest_float(key, float(low), float(high)))
            remaining -= (xyz[-1] - region.center[axis])**2
        h = np.r_[xyz, trial.suggest_float('t0', region.time_lower, region.time_upper)]
        if not region.contains(h):
            raise RuntimeError('Optuna proposed an inadmissible source')
        solution, loss, success, calls, warning_count = polish(h, problem.stations, observed, velocity, region, settings)
        if not region.contains(solution):
            raise RuntimeError('Inner refinement escaped original search limits')
        proposed.append(h); solutions.append(solution); losses.append(loss); successes.append(success)
        evaluations += calls
        bounded_warnings += warning_count
        trial.set_user_attr('polished_hypothesis', solution.tolist())
        trial.set_user_attr('local_optimizer_success', success)
        return loss

    study.optimize(objective, n_trials=settings['inner_trials'])
    best = int(np.argmin(losses))
    return EventFit(solutions[best], losses[best], np.asarray(proposed), np.asarray(solutions),
                    np.asarray(losses), np.asarray(successes), evaluations, bounded_warnings)


def fit_velocity(problem: Problem, velocity: float, settings: dict) -> tuple[np.ndarray, list[EventFit], float]:
    """Profile out every event independently and return the unnormalized global SSE."""
    fits = [fit_event(problem, i, velocity, settings) for i in range(len(problem.event_ids))]
    hypotheses = np.asarray([fit.hypothesis for fit in fits])
    residuals = arrivals(hypotheses, problem.stations, velocity) - problem.observed
    loss = float(np.sum(residuals**2))
    return hypotheses, fits, loss


def save_trial(path: Path, problem: Problem, velocity: float, hypotheses: np.ndarray,
               fits: list[EventFit], loss: float, elapsed: float, phase: str) -> None:
    """Atomic complete evaluation checkpoint with all event and station results."""
    temporary = path.with_suffix('.tmp.hd5')
    with h5py.File(temporary, 'w') as handle:
        handle.attrs.update(velocity_km_s=velocity, slowness_s_km=1 / velocity,
                            loss_sse_s2=loss, rmse_s=np.sqrt(loss / problem.observed.size),
                            wall_s=elapsed, phase=phase, completed=True)
        predicted = arrivals(hypotheses, problem.stations, velocity)
        for key, value in dict(hypotheses=hypotheses, predicted_arrivals_s=predicted,
                               observed_arrivals_s=problem.observed, residuals_s=predicted - problem.observed,
                               inner_proposals=[f.inner_proposals for f in fits],
                               inner_solutions=[f.inner_solutions for f in fits], inner_losses_s2=[f.inner_losses for f in fits],
                               inner_optimizer_success=[f.optimizer_success for f in fits],
                               slsqp_bounded_step_warnings=[f.bounded_step_warnings for f in fits]).items():
            handle.create_dataset(key, data=value, compression='gzip')
        handle.attrs['event_ids'] = json.dumps(problem.event_ids)
    temporary.replace(path)


def profile_search(problem: Problem, settings: dict, diagnostics: dict, folder: Path) -> optuna.Study:
    """Persistent TPE speed search; every evaluation has the same inner budget."""
    folder.mkdir(parents=True, exist_ok=True)
    sampler_path = folder / 'sampler.pickle'
    sampler = (pickle.loads(sampler_path.read_bytes()) if sampler_path.exists() else
               optuna.samplers.TPESampler(seed=settings['seed'], n_startup_trials=settings['startup_trials']))
    study = optuna.create_study(study_name='common_velocity', sampler=sampler,
                                storage='sqlite:///' + str((folder / 'optuna.sqlite3').resolve()),
                                direction='minimize', load_if_exists=True)
    lower, upper = settings['velocity_bounds_km_s']
    if not study.trials:
        values = [settings['initial_velocity_km_s']] + np.linspace(lower, upper, settings['coarse_velocity_trials']).tolist()
        for velocity in dict.fromkeys(values):
            study.enqueue_trial({'V': velocity}, user_attrs={'phase': 'coarse'})
    for running in study.get_trials(states=(optuna.trial.TrialState.RUNNING,)):
        study.tell(running.number, state=optuna.trial.TrialState.FAIL)
        study.enqueue_trial(running.params, user_attrs=running.user_attrs)

    def objective(trial: optuna.Trial) -> float:
        start = time.perf_counter()
        velocity = trial.suggest_float('V', lower, upper)
        path = folder / f'trial_{trial.number:05d}.hd5'
        hypotheses, fits, loss = fit_velocity(problem, velocity, settings)
        elapsed = time.perf_counter() - start
        save_trial(path, problem, velocity, hypotheses, fits, loss, elapsed, trial.user_attrs.get('phase', 'tpe'))
        trial.set_user_attr('file', path.name)
        trial.set_user_attr('wall_s', elapsed)
        trial.set_user_attr('inner_fits', len(fits) * settings['inner_trials'])
        return loss

    def callback(study: optuna.Study, trial: optuna.trial.FrozenTrial) -> None:
        sampler_path.write_bytes(pickle.dumps(study.sampler))
        row = dict(noise_ms=int(folder.name.split('_')[1]), trial=trial.number, V_km_s=trial.params['V'], S_s_km=1 / trial.params['V'],
                   total_loss_s2=trial.value, rmse_ms=1000 * np.sqrt(trial.value / problem.observed.size),
                   best_V_km_s=study.best_params['V'], best_loss_s2=study.best_value,
                   elapsed_s=trial.user_attrs['wall_s'], phase=trial.user_attrs.get('phase', 'tpe'))
        with (folder / 'progress.jsonl').open('a') as stream:
            stream.write(json.dumps(row) + '\n')
        print('VELOCITY_TRIAL ' + json.dumps(row), flush=True)

    def optimize(count: int) -> None:
        if count:
            study.optimize(objective, n_trials=count, callbacks=[callback])

    completed = study.get_trials(states=(optuna.trial.TrialState.COMPLETE,))
    target = settings['coarse_velocity_trials'] + 1 + settings['tpe_velocity_trials']
    optimize(max(0, target - len(completed)))
    # Refine the empirical 1-D profile with observation-derived quadratic proposals.
    # Optuna evaluates/manages these trials; no true speed or source is available.
    refinements = sum(t.user_attrs.get('phase') == 'parabolic_refinement' for t in study.trials
                      if t.state == optuna.trial.TrialState.COMPLETE)
    for _ in range(refinements, settings['parabolic_refinement_trials']):
        complete = study.get_trials(states=(optuna.trial.TrialState.COMPLETE,))
        unique = {t.params['V']: t.value for t in complete}
        best = study.best_params['V']
        points = sorted(unique, key=lambda x: abs(x - best))[:5]
        x = np.asarray(points) - best; y = np.asarray([unique[v] for v in points])
        quadratic = np.polynomial.polynomial.polyfit(x, y, 2)
        proposal = best - quadratic[1] / (2 * quadratic[2]) if quadratic[2] > 0 else best
        if not lower < proposal < upper:
            proposal = best
        if min(abs(proposal - v) for v in unique) < 1e-9:
            step = max(1e-7, (upper - lower) * .1**(2 + _ // 2))
            proposal = float(np.clip(best + (step if _ % 2 else -step), lower, upper))
        study.enqueue_trial({'V': float(proposal)}, user_attrs={'phase': 'parabolic_refinement'})
        optimize(1)
    # A separate narrow profile probes nearly equivalent speeds. Width uses only
    # observed residual loss/curvature and the declared reporting tolerance.
    done = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    if not any(t.user_attrs.get('phase') == 'profile_diagnostic' for t in done):
        best = study.best_params['V'];near = sorted(done, key=lambda t: abs(t.params['V'] - best))[:9]
        q = np.polynomial.polynomial.polyfit([t.params['V'] - best for t in near], [t.value for t in near], 2)
        tolerance = max(diagnostics['near_equivalent_relative_loss'] * study.best_value,
                        problem.observed.size * (diagnostics['near_equivalent_arrival_tolerance_ms'] / 1000)**2)
        width = 4 * np.sqrt(tolerance / max(q[2], 1e-12))
        width = min((upper - lower) / 4, max(width, 1e-4))
        for velocity in np.linspace(max(lower, best - width), min(upper, best + width), settings['profile_diagnostic_trials']):
            study.enqueue_trial({'V': float(velocity)}, user_attrs={'phase': 'profile_diagnostic'})
    waiting = study.get_trials(states=(optuna.trial.TrialState.WAITING,))
    optimize(len(waiting))
    return study
