"""Trial-local geometry/mean fixed points and exact affected-event objectives."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import numpy as np
from .data import Event, Hypothesis
from .state import ModelState, Transaction
from .rays import approximate_time, extract


class GeometryNotSettled(RuntimeError):
    """Finite repair budget exhausted: do not certify inconsistent ray votes."""
    def __init__(self, message, diagnostics=None):
        super().__init__(message)
        self.diagnostics = diagnostics or {}


class AffectedQueue:
    """An event appears at most once while pending; serializable in queue order."""
    def __init__(self, values=()):
        self.pending = deque()
        self.members = set()
        self.extend(values)

    def extend(self, events) -> None:
        for eid in events:
            if eid not in self.members:
                self.members.add(eid); self.pending.append(eid)

    def pop(self) -> str:
        eid = self.pending.popleft(); self.members.remove(eid)
        return eid

    def __bool__(self) -> bool:
        return bool(self.pending)


@dataclass
class Candidate:
    transaction: Transaction
    hypothesis: Hypothesis
    parameters: dict[str, float]
    score: float
    losses: dict[str, float]
    field: object
    geometry_passes: int
    approximate_times: dict[str, float]


def mse(event: Event, hypothesis: Hypothesis, field, solver) -> float:
    """Equal station weights, mean of squared absolute P-arrival residuals (s²)."""
    residuals = hypothesis.t0+solver.sample(field, event.receivers)-event.observed
    return float(np.mean(residuals**2))


def candidate(base: ModelState, event: Event, hypothesis: Hypothesis, parameters: dict[str, float],
              by_id: dict[str, Event], solver, config: dict) -> Candidate:
    """All trials start at base; only this event's ray votes are provisionally replaced.

    Changing membership changes the global mean, which can change membership
    again. Accept only a settled ray-vote fixed point. Previous training events
    are evaluated with the candidate global model, never with old cached times.
    """
    if set(parameters) != set(event.stations):
        raise ValueError('One independent contribution is required per admitted station')
    tx = base.transaction()
    field = solver.solve(base, hypothesis.xyz)
    rays = extract(solver, field, event, hypothesis, parameters, config['rays'], base)
    approximate = {}
    seen = set()
    geometry_changed = set()

    def failure(message):
        changed = tx.changed_cells().tolist()
        return GeometryNotSettled(message, dict(touched_voxels=sorted(tx.cells),
            changed_slowness_voxels=changed, geometry_changed_voxels=sorted(geometry_changed),
            geometry_passes=len(seen)))
    for iteration in range(1, config['processing']['max_geometry_passes']+1):
        memberships = tuple(tuple(sorted(ray.lengths)) for ray in rays)
        if memberships in seen:
            raise failure('Ray-vote membership cycle; candidate was not committed')
        seen.add(memberships)
        for ray in rays:
            tx.replace_ray(ray)
        # Fixed-path estimate is formed BEFORE an updated solve, for diagnostics
        # and a time-origin warm proposal. It is never the objective value.
        for sid in event.stations:
            old = base.rays.get((event.id, sid))
            if old:
                approximate[sid] = approximate_time(old, base, tx)
        field = solver.solve(tx, hypothesis.xyz, field)
        updated = extract(solver, field, event, hypothesis, parameters, config['rays'], tx)
        for old, new in zip(rays, updated):
            geometry_changed.update(set(old.lengths) ^ set(new.lengths))
        if tuple(tuple(sorted(ray.lengths)) for ray in updated) == memberships:
            for ray in updated:
                tx.replace_ray(ray)  # refresh lengths/time; N and means stay unchanged
            tx.hypotheses[event.id] = hypothesis.copied()
            losses = {event.id: mse(event, hypothesis, field, solver)}
            for eid, h in base.hypotheses.items():
                if eid != event.id:
                    other_field = solver.solve(tx, h.xyz)
                    losses[eid] = mse(by_id[eid], h, other_field, solver)
            others = [v for k, v in losses.items() if k != event.id]
            score = losses[event.id] + config['processing']['affected_events_weight']*(float(np.mean(others)) if others else 0.)
            return Candidate(tx, hypothesis.copied(), dict(parameters), score, losses, field,
                             iteration, approximate)
        rays = updated
    raise failure('Ray-vote geometry did not settle within the configured pass budget')


def affected_events(state: ModelState, changed: np.ndarray, solver, by_id: dict[str, Event],
                    config: dict) -> list[str]:
    """Use full numerical dependencies, including rays outside old cell membership.

    Membership is a cheap first hint. Every active event is then checked using
    the updated Eikonal, so a newly faster path outside old rays is not missed.
    Only the bounded solver cache keeps dense time fields.
    """
    affected = {rid[0] for c in changed for rid in state.voxel_rays.get(int(c), {})}
    tol = config['processing']['arrival_tolerance_s']
    for eid, h in state.hypotheses.items():
        event = by_id[eid]
        field = solver.solve(state, h.xyz)
        travel = solver.sample(field, event.receivers)
        for sid, tau in zip(event.stations, travel):
            old = state.rays.get((eid, sid))
            if old is None or abs(float(tau)-old.travel_time) > tol:
                affected.add(eid)
        # Geometry can change without a large receiver-time change. Check it,
        # including lost memberships, even if the ray missed every changed cell.
        params = {sid: state.rays[eid, sid].contribution for sid in event.stations}
        fresh = extract(solver, field, event, h, params, config['rays'], state)
        if any(set(ray.lengths) != set(state.rays[ray.id].lengths) for ray in fresh):
            affected.add(eid)
    return sorted(affected)
