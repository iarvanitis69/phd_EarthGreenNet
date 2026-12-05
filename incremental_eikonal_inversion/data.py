"""Read the previously inspected P-arrival schema and published event splits.

Only read-only geometry/origin/P-pick helpers are reused from the older method.
No waveform, frequency, ray-length or optimizer input is read.
"""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import h5py
import numpy as np
from eikonal_inversion.data import Grid, document
from new_idea_eikonal.data.loader import Event, load_inputs
from new_idea_eikonal.spacetime.hypoinverse import Hypothesis


def load_data(config: dict) -> tuple[Grid, list[Event], dict, dict]:
    """Preserve published arrival QC and splits; override only S-bound semantics."""
    adapter = dict(config, velocity_bounds=[0.8, 1.2], initial_estimates='boundaries', station_weights_csv=None)
    grid, events, splits, audit = load_inputs(adapter)
    low, high = config['slowness_bounds']
    grid = replace(grid, minimum=low * grid.reference, maximum=high * grid.reference)
    audit['bounds_kind'] = 'slowness factors; a=0 equals reference'
    audit['units'] = dict(distance='km', time='s', velocity='km/s', slowness='s/km')
    audit['pair_qc_is_input_membership_only'] = True
    # Earlier loading code collects station documents in a dictionary. Explicitly
    # reject duplicate/conflicting records here before accepting that dictionary.
    with h5py.File(Path(config['preprocessing']) / 'boundaries.hd5', 'r') as h:
        records = h['collections/boundaries/events/included']
        for event in events:
            seen = set()
            for name, dataset in records[event.id].items():
                if name == 'event.json':
                    continue
                doc = document(dataset)
                if doc.get('type') != 'station':
                    continue
                station = doc['data']['included']
                sid = doc.get('station', station.get('station'))
                if sid not in event.stations:
                    continue
                if sid in seen:
                    raise ValueError(f'Duplicate station P arrival: {event.id}/{sid}')
                seen.add(sid)
                pick = station['station_p_arrival']
                if pick.get('reliable') is False:
                    raise ValueError(f'Published station has an explicitly unreliable P pick: {event.id}/{sid}')
                phase = pick.get('phase_hint', pick.get('phase', 'P'))
                if not str(phase).upper().startswith('P'):
                    raise ValueError(f'Non-P pick in station_p_arrival: {event.id}/{sid}')
            if not np.isfinite(event.observed).all() or not np.isfinite(event.receivers).all():
                raise ValueError(f'Nonfinite observation/geometry in {event.id}')
    audit['counts'] = {key: dict(events=len(ids), stations=sum(len(e.stations) for e in events if e.id in ids),
                                observations=sum(len(e.stations) for e in events if e.id in ids))
                       for key, ids in splits.items()}
    audit['physical_pair_bound_diagnostics'] = {}
    smax=float(grid.maximum.max())
    for key in ('training','validation','test'):
        violations=[];total=0
        for event in events:
            if event.id not in splits[key]:
                continue
            for i in range(len(event.stations)):
                for j in range(i+1,len(event.stations)):
                    total+=1
                    observed=abs(float(event.observed[i]-event.observed[j]))
                    limit=smax*float(np.linalg.norm(event.receivers[i]-event.receivers[j]))
                    if observed>limit+1e-9:
                        violations.append(dict(event=event.id,stations=[event.stations[i],event.stations[j]],
                                               absolute_delta_t_s=observed,upper_bound_s=limit))
        audit['physical_pair_bound_diagnostics'][key]=dict(pairs=total,violations=violations,
            interpretation='Global S_max times station distance: necessary continuum bound, diagnostic only; no new exclusions.')
    return grid, events, splits, audit
