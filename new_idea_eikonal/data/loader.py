"""Common real-data reader; absolute station arrivals and immutable event splits."""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import csv
import json
import numpy as np
from eikonal_inversion.data import Grid, read_arrivals
from ..spacetime.hypoinverse import Hypothesis, utc
from .origins import read_origins
from ..model.grid import load_model

@dataclass
class Event:
    id: str
    stations: tuple[str,...]
    receivers: np.ndarray
    observed: np.ndarray
    weights: np.ndarray
    reference: Hypothesis
    anchor_utc: str
    provenance: dict

def load_inputs(config: dict) -> tuple[Grid,list[Event],dict,dict]:
    """Preserve existing memberships; exclude nothing without a recorded reason."""
    folder=Path(config['preprocessing']);grid=load_model(folder,config)
    origins,origin_audit=read_origins(folder,config['origin_consistency'])
    raw,audit=read_arrivals(folder,grid,config['max_pick_spread_seconds'])
    splits=json.loads(Path(config['splits_file']).read_text())
    assigned=[eid for key in ('training','validation','test') for eid in splits[key]]
    if len(assigned)!=len(set(assigned)):raise ValueError('Event split overlap')
    if set(assigned)!={e.id for e in raw}:raise ValueError('Splits do not match all accepted arrival events; no silent reassignment')
    sigmas={}
    if config['station_weights_csv']:
        with Path(config['station_weights_csv']).open(newline='') as stream:
            for row in csv.DictReader(stream):
                key=(row['event_id'],row['station']);value=float(row['sigma_seconds'])
                if key in sigmas or not np.isfinite(value) or value<=0:raise ValueError('Duplicate/invalid arrival uncertainty')
                sigmas[key]=value
    events=[];excluded=[]
    for event in raw:
        if event.id not in origins:raise ValueError(f'Missing saved source estimate: {event.id}')
        xyz,t0,metadata=origins[event.id]
        if not grid.contains(xyz):raise ValueError(f'HypoInverse source outside domain: {event.id}')
        bottom=float(grid.depth.flat[0]+grid.centers[...,2].flat[0]);depth=bottom-xyz[2]
        if not config['depth_limits_km'][0]<=depth<=config['depth_limits_km'][1]:
            raise ValueError(f'HypoInverse depth outside configured limits: {event.id}')
        if len(event.stations)<config['min_stations']:
            excluded.append(dict(event=event.id,reason='fewer_than_configured_min_stations',stations=len(event.stations)));continue
        anchor=min(utc(t) for t in event.arrival_utc)
        if sigmas and any((event.id,s) not in sigmas for s in event.stations):raise ValueError('Incomplete weights CSV')
        weights=np.array([1/sigmas[(event.id,s)]**2 if sigmas else 1. for s in event.stations])
        events.append(Event(event.id,event.stations,event.receivers.copy(),
            np.array([(utc(t)-anchor).total_seconds() for t in event.arrival_utc]),weights,
            Hypothesis(xyz.copy(),(t0-anchor).total_seconds()),anchor.isoformat(),
            dict(source=config['initial_estimates'],metadata=metadata,weights='inverse variance' if sigmas else 'uniform; no uncertainties supplied')))
    audit['explicit_new_exclusions']=excluded
    audit['initial_source_checks']=origin_audit
    audit['axes']='X east, Y north, Z up; km'
    ids={e.id for e in events}
    preserved={k:[eid for eid in values if eid in ids] for k,values in splits.items() if isinstance(values,list)}
    return grid,events,preserved,audit
