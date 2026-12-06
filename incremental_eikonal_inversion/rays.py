"""Downhill curved characteristics and exact polyline/voxel intersections."""
from __future__ import annotations

from types import SimpleNamespace
import numpy as np
from new_idea_eikonal.forward.ray_tracing import trace
from .geometry import voxel_lengths
from .state import Ray, ModelState, Transaction


def extract(solver, field, event, hypothesis, parameters: dict[str, float], settings: dict,
            model: ModelState | Transaction | None = None) -> list[Ray]:
    """One common source/t0; independent contribution scalar for each receiver."""
    travel = solver.sample(field, event.receivers)
    result = []
    for sid, receiver, tau, observed in zip(event.stations, event.receivers, travel, event.observed):
        if np.array_equal(receiver, hypothesis.xyz):
            path = np.asarray([receiver.copy(), hypothesis.xyz.copy()])
        else:
            path = trace(SimpleNamespace(solver=solver), field, hypothesis.xyz, receiver,
                         settings, times=field.times)
        lengths = voxel_lengths(path, solver.grid,settings).ravel()
        cells = np.flatnonzero(lengths > 0)
        slow = (model.slowness_values(cells) if isinstance(model, Transaction)
                else model.slowness.ravel()[cells] if model is not None else np.zeros(len(cells)))
        result.append(Ray(event.id, sid, parameters[sid], path,
                          {int(c): float(lengths[c]) for c in cells}, float(tau),
                          float(hypothesis.t0+tau-observed), field.key,
                          {int(c): float(v) for c, v in zip(cells, slow)} if model is not None else {}))
    return result


def approximate_time(old: Ray, base: ModelState, trial: Transaction) -> float:
    """Frozen curved-ray L*dS estimate only; never used as a final objective."""
    ids = np.asarray(list(old.lengths), dtype=int)
    if not len(ids):
        return old.travel_time
    lengths = np.asarray([old.lengths[int(i)] for i in ids])
    before = (np.asarray([old.sampled_slowness[int(i)] for i in ids]) if old.sampled_slowness
              else base.slowness.ravel()[ids])
    return float(old.travel_time + lengths @ (trial.slowness_values(ids)-before))
