"""Trial-local geometry/mean fixed points and exact affected-event objectives."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass,field as dataclass_field,replace
import time
import numpy as np
from .data import Event, Hypothesis
from .state import ModelState, Transaction
from .rays import approximate_time, extract
from .convergence import numeric_state,same_state,ray_lengths_close,a_close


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
    inner_trace: list[dict] = dataclass_field(default_factory=list)
    numerical_residuals: dict = dataclass_field(default_factory=dict)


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
    started=time.perf_counter()
    settings=config['voxel_averaging']
    tx = base.transaction()
    field = solver.solve(base, hypothesis.xyz)
    rays = extract(solver, field, event, hypothesis, parameters, config['rays'], base)
    approximate = {}
    seen = []
    geometry_changed = set()
    history=[]

    def losses_for(transaction,actual_field):
        losses={event.id:mse(event,hypothesis,actual_field,solver)}
        for eid,h in base.hypotheses.items():
            if eid!=event.id:losses[eid]=mse(by_id[eid],h,solver.solve(transaction,h.xyz),solver)
        other=[v for eid,v in losses.items() if eid!=event.id]
        score=losses[event.id]+config['processing']['affected_events_weight']*(float(np.mean(other)) if other else 0.)
        return losses,score

    def projection(new_rays):
        projected=base.transaction()
        projected.traversed=set(tx.traversed)
        for ray in new_rays:projected.replace_ray(ray)
        return projected

    def failure(message,cycle_length=0):
        changed = tx.changed_cells().tolist()
        losses,score=losses_for(tx,field)
        return GeometryNotSettled(message, dict(touched_voxels=sorted(tx.cells),
            changed_slowness_voxels=changed, geometry_changed_voxels=sorted(geometry_changed),
            geometry_passes=len(history),cycle_length=cycle_length,inner_trace=history,
            convergence_state='cycle' if cycle_length else 'iteration_budget_exhausted',
            max_abs_delta_a=max((r['max_abs_delta_a'] for r in history),default=0.),
            l2_delta_a=max((r['l2_delta_a'] for r in history),default=0.),
            mse_s2=losses[event.id],rmse_s=float(np.sqrt(losses[event.id])),losses=losses,score=score,
            travel_time_changes_s=history[-1]['travel_time_changes_s'] if history else [],
            wall_s=time.perf_counter()-started))
    for iteration in range(1, config['processing']['max_geometry_passes']+1):
        touched=set(tx.cells)
        for ray in rays:
            touched.update(ray.lengths)
            old=tx.rays.get(ray.id,base.rays.get(ray.id))
            if old:touched.update(old.lengths)
        ids=tx.expand_cells(touched)
        before=tx.overlay_a(ids)
        previous_times=solver.sample(field,event.receivers)
        for ray in rays:
            tx.replace_ray(ray)
        da=tx.overlay_a(ids)-before
        # Fixed-path estimate is formed BEFORE an updated solve, for diagnostics
        # and a time-origin warm proposal. It is never the objective value.
        for sid in event.stations:
            old = base.rays.get((event.id, sid))
            if old:
                approximate[sid] = approximate_time(old, base, tx)
        field = solver.solve(tx, hypothesis.xyz, field)
        updated = extract(solver, field, event, hypothesis, parameters, config['rays'], tx)
        tau=solver.sample(field,event.receivers)
        changes=[]
        for old, new in zip(rays, updated):
            geometry_changed.update(set(old.lengths) ^ set(new.lengths))
            common=set(old.lengths)&set(new.lengths)
            changes.append(dict(station_id=old.station_id,added_voxels=sorted(set(new.lengths)-set(old.lengths)),
                removed_voxels=sorted(set(old.lengths)-set(new.lengths)),
                retained_length_changes={str(cell):[old.lengths[cell],new.lengths[cell]] for cell in common
                                         if old.lengths[cell]!=new.lengths[cell]}))
        history.append(dict(iteration=iteration,max_abs_delta_a=float(np.max(abs(da),initial=0.)),
            l2_delta_a=float(np.linalg.norm(da)),travel_times_s=tau.tolist(),
            travel_time_changes_s=(tau-previous_times).tolist(),ray_changes=changes))
        projected=projection(updated)
        settled,a_residual=a_close(tx,projected,settings)
        if settled:
            # Store the fresh geometric lengths, then recompute the EXACT
            # Eikonal for their means. Certify the remaining coupling residual;
            # no old path is pinned and no arithmetic/weighted update is damped.
            certified=solver.solve(projected,hypothesis.xyz,field)
            fresh=extract(solver,certified,event,hypothesis,parameters,config['rays'],projected)
            next_projection=projection(fresh)
            fixed,a_error=a_close(projected,next_projection,settings)
            travel_error=float(np.max(abs(solver.sample(certified,event.receivers)-tau),initial=0.))
            if (fixed and ray_lengths_close(updated,fresh,settings)
                    and travel_error<=settings['convergence_time_atol_s']):
                for ray in updated:
                    k=event.stations.index(ray.station_id)
                    travel=float(solver.sample(certified,event.receivers)[k])
                    projected.replace_ray(replace(ray,travel_time=travel,residual=hypothesis.t0+travel-event.observed[k],
                                                   model_version=certified.key))
                projected.hypotheses[event.id]=hypothesis.copied()
                losses,score=losses_for(projected,certified)
                return Candidate(projected,hypothesis.copied(),dict(parameters),score,losses,certified,
                    iteration,approximate,history,dict(a_fixed_point_residual=a_error,
                    travel_time_residual_s=travel_error,averaging_mode=base.mode))
        state=numeric_state(tx,rays,tau)
        for previous_iteration,old_state in seen:
            if same_state(state,old_state,settings):
                raise failure('Ray-vote numerical cycle; candidate was not committed',iteration-previous_iteration)
        seen.append((iteration,state))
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
        if not ray_lengths_close(fresh,[state.rays[ray.id] for ray in fresh],config['voxel_averaging']):
            affected.add(eid)
    return sorted(affected)
