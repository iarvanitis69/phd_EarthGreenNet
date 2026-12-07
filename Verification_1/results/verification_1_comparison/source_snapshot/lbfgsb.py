"""Joint 401-variable L-BFGS-B with exact analytic chain derivatives.

A cube-to-ball bijection followed by a radial clipped-domain bijection keeps
every physical source inside the ORIGINAL clipped sphere. There are no penalty
terms, independent voxel parameters, adjoints, or finite-difference gradients.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import time

import h5py
import numpy as np
from scipy.optimize import minimize, OptimizeResult

from Verification_1.data import Problem


@dataclass
class SourceMap:
    """Analytic map from a closed unit cube to each clipped original sphere.

    First use the spherified-cube map b_i=u_i*sqrt(1-u_j²/2-u_k²/2+u_j²u_k²/3).
    It maps the cube onto the complete unit ball. Along each direction, deform
    radius r above an interior core r0 linearly to the physical admissible ray
    length ell=min(sphere radius, first domain/depth-face intersection)/R.
    The core is unchanged. The map is a bijection, covers the complete original
    domain, and has an identity neighborhood around the initial source.
    """
    problem: Problem

    def __post_init__(self):
        self.centers = np.asarray([r.center for r in self.problem.regions])
        self.radius = np.asarray([r.radius for r in self.problem.regions])
        self.lower = np.asarray([r.lower for r in self.problem.regions])
        self.upper = np.asarray([r.upper for r in self.problem.regions])
        face_distance = np.minimum(self.centers - self.lower, self.upper - self.centers).min(axis=1)
        if (face_distance <= 0).any():
            raise ValueError('This analytic interior-source map requires initial centers strictly inside the domain')
        self.core = np.minimum(.5, .5 * face_distance / self.radius)
        self.time_middle = np.asarray([.5 * (r.time_lower + r.time_upper) for r in self.problem.regions])
        self.time_half = np.asarray([.5 * (r.time_upper - r.time_lower) for r in self.problem.regions])

    def coordinates(self, cube: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return physical XYZ and d(XYZ)/d(cube), piecewise analytically."""
        if (abs(cube) > 1 + 1e-12).any():
            raise ValueError('L-BFGS-B variables escaped the unit cube')
        cube = np.clip(cube, -1., 1.)
        count = len(cube);ball = np.empty_like(cube);jac_ball = np.zeros((count, 3, 3))
        for i in range(3):
            j, k = [axis for axis in range(3) if axis != i]
            root = np.sqrt(1 - .5 * (cube[:, j]**2 + cube[:, k]**2) + cube[:, j]**2 * cube[:, k]**2 / 3)
            ball[:, i] = cube[:, i] * root
            jac_ball[:, i, i] = root
            jac_ball[:, i, j] = cube[:, i] * cube[:, j] * (-1 + 2 * cube[:, k]**2 / 3) / (2 * root)
            jac_ball[:, i, k] = cube[:, i] * cube[:, k] * (-1 + 2 * cube[:, j]**2 / 3) / (2 * root)
        norm = np.linalg.norm(ball, axis=1)
        displacement = self.radius[:, None] * ball
        jac_deform = self.radius[:, None, None] * np.broadcast_to(np.eye(3), (count, 3, 3)).copy()
        outer = norm > self.core
        if outer.any():
            b = ball[outer];r = norm[outer];R = self.radius[outer];core = self.core[outer]
            direction = b / r[:, None]
            # First positive intersection with the actual domain/depth faces.
            face_delta = np.where(direction >= 0, self.upper[outer] - self.centers[outer],
                                   self.lower[outer] - self.centers[outer])
            travel = np.full_like(direction, np.inf)
            np.divide(face_delta, direction, out=travel, where=abs(direction) > 1e-15)
            axis = np.argmin(travel, axis=1);box_length = travel[np.arange(len(r)), axis]
            clipped = box_length < R
            ell = np.minimum(box_length, R) / R
            grad_ell = np.zeros_like(b)
            if clipped.any():
                bc = b[clipped];rc = r[clipped];dc = direction[clipped];ax = axis[clipped]
                basis = np.eye(3)[ax]
                grad_ell[clipped] = ell[clipped, None] * (dc / rc[:, None] - basis / bc[np.arange(len(bc)), ax, None])
            slope = (ell - core) / (1 - core)
            rho = core + (r - core) * slope
            grad_rho = slope[:, None] * direction + ((r - core) / (1 - core))[:, None] * grad_ell
            dd = np.einsum('ei,ej->eij', direction, direction)
            jac_deform[outer] = R[:, None, None] * ((rho / r)[:, None, None] * (np.eye(3)[None] - dd)
                                                  + np.einsum('ei,ej->eij', direction, grad_rho))
            displacement[outer] = R[:, None] * rho[:, None] * direction
        xyz = self.centers + displacement
        jacobian = np.einsum('eij,ejk->eik', jac_deform, jac_ball)
        return xyz, jacobian

    def decode(self, parameters: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Four variables per event; t0 remains common to all its stations."""
        latent = parameters[:-1].reshape(-1, 4)
        xyz, jacobian = self.coordinates(latent[:, :3])
        hypotheses = np.column_stack((xyz, self.time_middle + self.time_half * latent[:, 3]))
        return hypotheses, jacobian


class Objective:
    """Analytic SSE and all 401 derivatives; no synthetic truth interface."""
    def __init__(self, problem: Problem):
        self.problem = problem;self.mapping = SourceMap(problem);self.calls = 0

    def __call__(self, parameters: np.ndarray) -> tuple[float, np.ndarray]:
        hypotheses, source_jacobian = self.mapping.decode(parameters)
        velocity = parameters[-1]
        displacement = hypotheses[:, None, :3] - self.problem.stations[None]
        distances = np.linalg.norm(displacement, axis=2)
        # A common known temporal anchor is subtracted on BOTH sides.
        residual = ((hypotheses[:, 3] - self.problem.initial[:, 3])[:, None] + distances / velocity
                    - (self.problem.observed - self.problem.initial[:, 3, None]))
        grad_xyz = 2 * np.sum(residual[..., None] * displacement / np.maximum(distances[..., None], 1e-14) / velocity, axis=1)
        grad = np.empty((len(hypotheses), 4))
        grad[:, :3] = np.einsum('eij,ei->ej', source_jacobian, grad_xyz)
        grad[:, 3] = 2 * self.mapping.time_half * residual.sum(axis=1)
        grad_velocity = -2 * np.sum(residual * distances) / velocity**2
        self.calls += 1
        return float(np.sum(residual**2)), np.r_[grad.ravel(), grad_velocity]


def solve(problem: Problem, physical_settings: dict, settings: dict, folder: Path,
          level: int) -> tuple[OptimizeResult, np.ndarray, list[dict]]:
    """One joint L-BFGS-B fit starting from the SAME catalog and V=6 guess."""
    folder.mkdir(parents=True, exist_ok=True)
    objective = Objective(problem)
    initial = np.zeros(4 * len(problem.event_ids) + 1)
    initial[-1] = physical_settings['initial_velocity_km_s']
    # Compensate only roundoff in the midpoint of the unchanged t0 interval.
    initial[:-1].reshape(-1, 4)[:, 3] = (problem.initial[:, 3] - objective.mapping.time_middle) / objective.mapping.time_half
    bounds = [(-1., 1.)] * (len(initial) - 1) + [tuple(physical_settings['velocity_bounds_km_s'])]
    history = [];start = time.perf_counter();cpu_start = time.process_time()

    def callback(parameters: np.ndarray) -> None:
        value, gradient = objective(parameters)
        row = dict(iteration=len(history) + 1, total_loss_s2=value,
                   arrival_rmse_ms=1000 * np.sqrt(value / problem.observed.size),
                   velocity_km_s=float(parameters[-1]), slowness_s_km=float(1 / parameters[-1]),
                   gradient_infinity_norm=float(np.max(abs(gradient))), wall_s=time.perf_counter() - start)
        history.append(row)
        if len(history) == 1 or len(history) % settings['print_every_iterations'] == 0:
            print('LBFGSB_ITERATION ' + json.dumps(dict(noise_ms=level, **row)), flush=True)
            temp = folder / 'checkpoint.tmp.hd5'
            with h5py.File(temp, 'w') as handle:
                handle.create_dataset('parameters', data=parameters)
                handle.attrs['iteration'] = len(history)
            temp.replace(folder / 'checkpoint.hd5')

    result = minimize(objective, initial, jac=True, method='L-BFGS-B', bounds=bounds,
                      callback=callback, options=dict(maxiter=settings['max_iterations'],
                          maxfun=settings['max_function_evaluations'], gtol=settings['gradient_tolerance'],
                          ftol=settings['relative_function_tolerance'], maxcor=settings['max_corrections'],
                          maxls=settings['max_line_search_steps']))
    result['wall_s'] = time.perf_counter() - start
    result['cpu_s'] = time.process_time() - cpu_start
    result['objective_calls_including_progress'] = objective.calls
    hypotheses, _ = objective.mapping.decode(result.x)
    if not all(region.contains(h) for region, h in zip(problem.regions, hypotheses)):
        raise RuntimeError('A source escaped the exact original bounds')
    return result, hypotheses, history
