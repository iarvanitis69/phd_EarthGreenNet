"""Load station observations from published pair membership and existing splits."""
from __future__ import annotations

import csv
from dataclasses import dataclass
import json
from pathlib import Path
from urllib.parse import unquote

import h5py
import numpy as np

from eikonal_inversion.data import Grid, document
from ..model.grid import load_model
from ..spacetime.hypoinverse import Hypothesis, utc
from .origins import read_origins

PAIR_TABLE = 'arrival_compatibility/included'


@dataclass
class Event:
    id: str
    stations: tuple[str, ...]
    receivers: np.ndarray
    observed: np.ndarray
    weights: np.ndarray
    reference: Hypothesis
    anchor_utc: str
    provenance: dict
    station_pairs: tuple[tuple[str, str], ...] = ()


def load_inputs(config: dict) -> tuple[Grid, list[Event], dict, dict]:
    folder = Path(config['preprocessing'])
    grid = load_model(folder, config)
    splits_file = Path(config['splits_file'])
    if splits_file.suffix == '.json':
        splits = json.loads(splits_file.read_text())
    else:
        with h5py.File(splits_file, 'r') as archive:
            if splits_file.name == 'verification.hd5':
                group = archive.get('dataset_split')
                if (group is None or group.attrs.get('pair_fingerprint')
                        != archive['arrival_compatibility'].attrs.get('fingerprint')):
                    raise ValueError(f'{splits_file}: run create_input_tensor_files to publish current event splits')
                splits = {key: group[name].asstr()[:].tolist() for key, name in (
                    ('training', 'training'), ('validation', 'verification'),
                    ('test', 'test'), ('pilot_training', 'pilot_training'))}
            else:
                splits = {key: [unquote(eid) for eid in archive[f'{key}_set']]
                          for key in ('training', 'validation', 'test', 'pilot_training')
                          if key != 'pilot_training' or 'pilot_training_set' in archive}
    assigned = [eid for key in ('training', 'validation', 'test') for eid in splits[key]]
    if len(assigned) != len(set(assigned)):
        raise ValueError('Event split overlap')
    pilot = splits.get('pilot_training', [])
    if len(pilot) != len(set(pilot)) or set(pilot) - set(splits['training']):
        raise ValueError('Pilot events must be a unique subset of training')

    pairs_by_event = {}
    with h5py.File(folder / 'verification.hd5', 'r') as archive:
        for row in archive[PAIR_TABLE].fields(['event_id', 'station_1', 'station_2'])[:]:
            eid, first, second = (value.decode('utf-8') for value in row)
            pairs_by_event.setdefault(eid, []).append((first, second))

    selected = set(assigned) & pairs_by_event.keys()
    if not selected:
        raise ValueError('No split events have published included arrival pairs')
    origins, origin_audit = read_origins(folder, config['origin_consistency'], selected)
    audit = dict(pair_source=f'verification.hd5: {PAIR_TABLE}',
                 included_pairs=sum(len(pairs_by_event[eid]) for eid in selected),
                 explicit_new_exclusions=[dict(event=eid, reason='no_published_included_pairs')
                                          for eid in assigned if eid not in selected],
                 initial_source_checks=origin_audit, axes='X east, Y north, Z up; km')

    sigmas = {}
    if config['station_weights_csv']:
        with Path(config['station_weights_csv']).open(newline='') as stream:
            for row in csv.DictReader(stream):
                key = (row['event_id'], row['station'])
                value = float(row['sigma_seconds'])
                if key in sigmas or not np.isfinite(value) or value <= 0:
                    raise ValueError('Duplicate/invalid arrival uncertainty')
                sigmas[key] = value

    events = []
    with h5py.File(folder / 'boundaries.hd5', 'r') as archive:
        records = archive['collections/boundaries/events/included']
        for eid in assigned:
            if eid not in selected:
                continue
            pairs = tuple(pairs_by_event[eid])
            station_ids = {station for pair in pairs for station in pair}
            stations = tuple(sorted(station_ids))
            receiver_records = {}
            for name, dataset in records[eid].items():
                if name == 'event.json':
                    continue
                doc = document(dataset)
                if doc.get('type') != 'station':
                    continue
                station = doc['data']['included']
                sid = doc.get('station', station.get('station'))
                if sid in station_ids:
                    receiver_records[sid] = station

            missing = station_ids - receiver_records.keys()
            if missing:
                raise ValueError(f'{eid}: published pair stations missing from boundaries: {sorted(missing)}')
            receivers = np.asarray([receiver_records[sid]['cart'] for sid in stations], dtype=float)
            arrivals = [utc(receiver_records[sid]['station_p_arrival']['time']) for sid in stations]
            anchor = min(arrivals)
            if sigmas and any((eid, sid) not in sigmas for sid in stations):
                raise ValueError('Incomplete weights CSV')
            weights = np.array([1 / sigmas[eid, sid]**2 if sigmas else 1. for sid in stations])
            xyz, t0, metadata = origins[eid]
            if not grid.contains(xyz) or any(not grid.contains(receiver) for receiver in receivers):
                raise ValueError(f'{eid}: published event or receiver outside the inversion grid')
            events.append(Event(eid, stations, receivers,
                np.array([(arrival - anchor).total_seconds() for arrival in arrivals]), weights,
                Hypothesis(xyz.copy(), (t0 - anchor).total_seconds()), anchor.isoformat(),
                dict(source=config['initial_estimates'], metadata=metadata,
                     weights='inverse variance' if sigmas else 'uniform; no uncertainties supplied'),
                station_pairs=pairs))

    preserved = {key: [eid for eid in values if eid in selected]
                 for key, values in splits.items() if isinstance(values, list)}
    return grid, events, preserved, audit
