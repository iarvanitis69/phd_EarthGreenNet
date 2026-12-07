"""Bounded local updates and data-only resolution for the three-dimensional pilot."""
import numpy as np
from scipy.linalg import svd
from scipy.optimize import lsq_linear, linprog, minimize

from .model import peak, predict, voxel_lengths

RMSE = lambda x: np.sqrt(np.mean(np.asarray(x)**2))


def location_j(engine, model, sources, pairs, geometry, times, step=.01):
    """Three source derivatives on the current branch; recomputed in line search."""
    rows = np.zeros((len(pairs), sources.size))
    for j, (e, _) in enumerate(pairs):
        point = sources[e]
        weights = peak(times[j], engine.frequency)[1]
        for path, weight in zip(geometry[0][j], weights):
            endpoint = engine.xyz[path[0]]
            for d, unit in enumerate(np.eye(3)):
                def integral(where):
                    ids, lengths = voxel_lengths(where, endpoint, engine.grid)
                    return lengths @ model[ids]
                plus = integral(point + step*unit)
                minus = integral(point - step*unit)
                rows[j, 3*e+d] += weight*(plus-minus)/(2*step)
    return rows


def nuisance_projection(design, nuisance):
    u, s, _ = svd(nuisance, full_matrices=False)
    rank = np.count_nonzero(s > (s[0]*max(nuisance.shape)*np.finfo(float).eps if len(s) else 0))
    u = u[:, :rank]
    return design - u @ (u.T @ design)


def resolution(j, size, active):
    _, s, vt = svd(j, full_matrices=False)
    rank = int(np.sum(s > s[0]*max(j.shape)*np.finfo(float).eps)) if len(s) else 0
    effective = int(np.sum(s > s[0]*.005)) if len(s) else 0
    diagonal = np.zeros(size)
    diagonal[active] = np.sum(vt[:effective]**2, axis=0)
    sensitivity = np.zeros(size)
    sensitivity[active] = np.linalg.norm(j, axis=0)
    return dict(singular_values=s, rank=rank, effective_rank=effective, nullity=size-rank,
                condition=s[0]/s[rank-1] if rank else np.inf, resolution=diagonal,
                sensitivity=sensitivity)


def fit(engine, ref, initial, stations, pairs, target, joint=False, iterations=3, initial_forward=None):
    model, sources = ref.copy(), initial.copy()
    tags = pairs[:, 0]
    origins = np.eye(len(sources))[tags]
    count = origins.sum(axis=0)
    def remove_origin(x):
        return x - origins @ ((origins.T @ x) / count.reshape((-1,) + (1,)*(x.ndim-1)))
    def forward(m, x):
        return predict(engine, m, x, stations, pairs)
    current = forward(model, sources) if initial_forward is None else initial_forward
    history = []
    volume_min = engine.grid.origin
    volume_max = volume_min + engine.grid.spacing * engine.grid.shape
    scale = .1 * ref
    for _ in range(iterations):
        residual = remove_origin(target-current[0])
        active = current[1].getnnz(axis=0)>0
        slow = current[1][:, active].toarray()*scale[active]
        design = slow
        lower = (.8*ref[active]-model[active])/scale[active]
        upper = (1.2*ref[active]-model[active])/scale[active]
        if joint:
            local = location_j(engine, model, sources, pairs, current[3], current[4])
            design = np.column_stack((slow, local))
            lower = np.r_[lower, np.maximum(volume_min+.015-sources, -.8).ravel()]
            upper = np.r_[upper, np.minimum(volume_max-.015-sources, .8).ravel()]
        design = remove_origin(design)
        u, s, vt = svd(design, full_matrices=False)
        keep = s > s[0]*.005
        rows = s[keep, None]*vt[keep]
        damping = .08
        target_low_rank = u[:, keep].T @ residual
        if design.shape[1] < 350:
            bounded = lsq_linear(np.vstack((rows, damping*np.eye(design.shape[1]))),
                                 np.r_[target_low_rank, np.zeros(design.shape[1])],
                                 bounds=(lower, upper), method='bvls', tol=1e-8)
        else:
            def objective(delta):
                error = rows @ delta - target_low_rank
                return (.5*(error @ error + damping**2*(delta @ delta)),
                        rows.T @ error + damping**2*delta)
            bounded = minimize(objective, np.zeros(design.shape[1]), jac=True,
                               bounds=list(zip(lower, upper)), method='L-BFGS-B',
                               options={'gtol': 1e-8, 'maxiter': 700, 'ftol': 1e-13})
        if not bounded.success:
            raise RuntimeError(bounded.message)
        step = bounded.x
        accepted = False
        for alpha in (1., .5, .25, .125, .0625):
            candidate = model.copy()
            candidate[active] += alpha*scale[active]*step[:active.sum()]
            points = sources + alpha*step[active.sum():].reshape(-1, 3) if joint else sources
            proposal = forward(candidate, points)
            error = RMSE(remove_origin(target-proposal[0]))
            if error+1e-9 < RMSE(residual):
                changed = np.mean([a != b for a,b in zip(proposal[3][0],current[3][0])])
                jump = abs(remove_origin(proposal[0]-current[0]) - alpha*(design @ step))
                history.append((alpha, error, changed, float(np.max(jump))))
                model, sources, current = candidate, points, proposal
                accepted = True
                break
        if not accepted:
            break
    active = current[1].getnnz(axis=0)>0
    slow = current[1][:, active].toarray()*scale[active]
    local = location_j(engine, model, sources, pairs, current[3], current[4]) if joint else np.empty((len(pairs), 0))
    nuisance = np.column_stack((origins, local))
    projected = nuisance_projection(slow, nuisance)
    stats = resolution(projected, len(model), active)
    joint_stats = resolution(np.column_stack((slow,nuisance)), len(model)+nuisance.shape[1],
                             np.r_[active, np.ones(nuisance.shape[1], dtype=bool)])
    for name in ('rank','effective_rank','nullity','condition','singular_values'):
        stats['joint_'+name] = joint_stats[name]
    return (model, sources, (origins.T@(target-current[0]))/count, current,
            stats, np.asarray(history).reshape(-1,4), projected, active, remove_origin(target-current[0]))


def allowable(model, ref, projected, active, residual, tolerance=.01):
    """Exact extrema of a local linear residual polytope, with a fixed nuisance projection."""
    low, high = .8*ref, 1.2*ref
    scale = .1*ref[active]
    bounds=list(zip((low[active]-model[active])/scale, (high[active]-model[active])/scale))
    matrix=np.vstack((projected,-projected))
    # Fix the admissible maximum residual before profiling any voxel.
    budget = tolerance
    if max(abs(residual)) > budget:
        raise ValueError("The converged model is outside the prespecified local residual budget")
    rhs=np.r_[budget+residual,budget-residual]
    for j, k in enumerate(np.flatnonzero(active)):
        objective = np.zeros(len(bounds))
        objective[j] = 1.
        for sign, store in ((1,low),(-1,high)):
            result = linprog(sign*objective, A_ub=matrix, b_ub=rhs, bounds=bounds, method='highs')
            if not result.success:
                raise RuntimeError(result.message)
            store[k] = model[k]+scale[j]*result.x[j]
    return low, high, budget
