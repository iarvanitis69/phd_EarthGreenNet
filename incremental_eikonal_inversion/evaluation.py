"""Frozen-model evaluation, separately at catalog and relocated event origins."""
from __future__ import annotations

import json
from pathlib import Path
import h5py
import numpy as np
from .search import search


def metrics(residuals: list[np.ndarray]) -> dict:
    """Event-balanced MSE plus explicit pair-free station residual summaries."""
    if not residuals:
        return dict(events=0, observations=0, mse=None, rmse_s=None, mae_s=None)
    values = np.concatenate(residuals)
    mse = float(np.mean([np.mean(r**2) for r in residuals]))
    return dict(events=len(residuals), observations=len(values), mse=mse, rmse_s=float(np.sqrt(mse)),
                rmse_ms=float(1000*np.sqrt(mse)), mae_s=float(np.mean([np.mean(abs(r)) for r in residuals])),
                station_weighted_mse=float(np.mean(values**2)), median_absolute_s=float(np.median(abs(values))),
                max_absolute_s=float(np.max(abs(values))))


def evaluate(state, events, solver, config, folder: Path, *, relocate: bool = True) -> dict:
    """Picks may relocate held-out sources, but cannot update any model field/vote.

    Relocated held-out loss is a conditional fit using those events' picks;
    report it separately from catalog-source generalization, never as blind fit.
    """
    folder.mkdir(parents=True, exist_ok=True)
    signature = (state.version, state.a.tobytes(), state.A.tobytes(), state.N.tobytes(), tuple(state.rays))
    by_id = {e.id: e for e in events}
    summary = {}; all_rows = {}
    for label in ('catalog', 'relocated') if relocate else ('catalog',):
        residuals = []; rows = []
        for i, event in enumerate(events):
            hypothesis = event.reference.copied()
            if label == 'relocated':
                hypothesis = search(state, event, by_id, solver, config, folder/'relocation'/str(i), adjust_rays=False).hypothesis
            field = solver.solve(state, hypothesis.xyz)
            travel = solver.sample(field, event.receivers)
            predicted = hypothesis.t0+travel
            residual = predicted-event.observed; residuals.append(residual)
            rows.append((event, hypothesis, travel, predicted, residual))
        summary[label] = metrics(residuals); all_rows[label] = rows
    after = (state.version, state.a.tobytes(), state.A.tobytes(), state.N.tobytes(), tuple(state.rays))
    if signature != after:
        raise RuntimeError('Held-out evaluation modified the shared model')
    temporary = folder/'arrivals.tmp.hd5'
    with h5py.File(temporary, 'w') as archive:
        archive.attrs.update(config_id=config['config_id'], model_version=state.version,
                             origin_reference='seconds relative to saved event anchor UTC')
        for label, rows in all_rows.items():
            group = archive.create_group(label)
            group.attrs['metrics'] = json.dumps(summary[label])
            for i, (event, h, travel, predicted, residual) in enumerate(rows):
                g = group.create_group(str(i)); g.attrs.update(event_id=event.id, anchor_utc=event.anchor_utc,
                                                               t0_offset_s=h.t0)
                g.create_dataset('station_ids', data=np.asarray(event.stations, dtype=h5py.string_dtype()))
                for key, value in dict(hypocenter=h.xyz, catalog_hypocenter=event.reference.xyz,
                                       receivers=event.receivers, observed=event.observed,
                                       travel_times=travel, predicted=predicted, residual=residual).items():
                    g.create_dataset(key, data=value)
    temporary.replace(folder/'arrivals.hd5')
    (folder/'metrics.json').write_text(json.dumps(summary, indent=2))
    return summary
