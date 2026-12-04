"""Read the inspected preprocessing document-store HDF5 schema, never spectra.

Coordinates are the stored study-area Cartesian coordinates: X north, Y east,
Z up, in km. JSON wrapper ``depth`` is document nesting, NOT physical depth.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime
import itertools
import json
import logging
import time
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import yaml


def unwrap(value: Any) -> Any:
    """Decode Mongo extended JSON numeric scalars recursively."""
    if isinstance(value, dict):
        for key in ('$numberDouble', '$numberInt', '$numberLong', '$numberDecimal'):
            if key in value and len(value) == 1:
                return float(value[key]) if key in ('$numberDouble', '$numberDecimal') else int(value[key])
        return {key: unwrap(item) for key, item in value.items()}
    if isinstance(value, list):
        return [unwrap(item) for item in value]
    return value


def document(dataset: h5py.Dataset) -> dict:
    """Read a JSON document stored as scalar text or an array of text lines."""
    value = dataset.asstr()[()]
    text = value if isinstance(value, str) else '\n'.join(np.asarray(value).ravel())
    return unwrap(json.loads(text))


@dataclass
class Grid:
    centers: np.ndarray
    origin: np.ndarray
    spacing: np.ndarray
    depth: np.ndarray
    reference: np.ndarray
    minimum: np.ndarray
    maximum: np.ndarray

    @property
    def shape(self) -> tuple[int, int, int]:
        return self.reference.shape

    def contains(self, point: np.ndarray) -> bool:
        point = np.asarray(point, dtype=float)
        return (point.shape == (3,) and np.isfinite(point).all()
                and (point >= self.origin - 1e-9).all()
                and (point <= self.origin + np.asarray(self.shape) * self.spacing + 1e-9).all())


@dataclass
class Event:
    id: str
    source: np.ndarray
    stations: tuple[str, ...]
    receivers: np.ndarray
    arrival_utc: tuple[str, ...]
    arrival_relative: np.ndarray
    pair_i: np.ndarray
    pair_j: np.ndarray
    observed: np.ndarray

    @property
    def n_pairs(self) -> int:
        return len(self.observed)


def load_grid(folder: Path, bounds: dict, reference_velocity_model: str = 'velocity_model_valianatos') -> Grid:
    """Load complete voxel centers and derive physical depth from YAML transform."""
    config = yaml.safe_load((folder / 'config.yaml').read_text(encoding='utf-8'))
    with h5py.File(folder / 'voxel_info.hd5', 'r') as handle:
        records = handle['collections/voxel_info/records']
        voxels = []
        for record in records.values():
            doc = document(record)
            value = doc['data']['value']
            index = tuple(int(v) for v in value['voxel'].split(','))
            voxels.append((index, np.asarray(value['coords'], dtype=float)))
        metadata = document(handle['collections/voxel_info/metrics/metrics.json'])
    if not voxels:
        raise ValueError('voxel_info.hd5 contains no voxel records.')
    shape = tuple(np.max([i for i, _ in voxels], axis=0) + 1)
    if any(n < 1 for n in shape) or len(voxels) != int(np.prod(shape)):
        raise ValueError('Voxel indices do not describe a complete rectangular 3-D grid.')
    centers = np.full((*shape, 3), np.nan)
    for index, xyz in voxels:
        if min(index) < 0 or np.isfinite(centers[index]).any() or xyz.shape != (3,):
            raise ValueError(f'Invalid/duplicate voxel index: {index}')
        centers[index] = xyz
    corners = config['STUDY_AREA']['corners']
    corner_points = np.asarray([v['local'] for v in corners.values()], dtype=float)
    origin, end = corner_points.min(axis=0), corner_points.max(axis=0)
    spacing = (end - origin) / shape
    if not np.isfinite(centers).all() or (spacing <= 0).any():
        raise ValueError('Invalid voxel coordinates or cell dimensions.')
    expected = np.stack(np.meshgrid(*[origin[d] + (np.arange(shape[d]) + .5) * spacing[d]
                                     for d in range(3)], indexing='ij'), axis=-1)
    if not np.allclose(centers, expected, rtol=0, atol=1e-6):
        raise ValueError('Stored voxel indices must correspond to X, Y, Z on a regular Cartesian grid.')
    header = metadata.get('header', {})
    if 'number_of_voxels' in header and int(header['number_of_voxels']) != int(np.prod(shape)):
        raise ValueError('Voxel metadata count conflicts with stored centers.')
    z0, z1 = corners['bottom_SW']['local'][2], corners['top_SW']['local'][2]
    d0, d1 = corners['bottom_SW']['geo'][2], corners['top_SW']['geo'][2]
    if z1 <= z0 or not np.isclose((d1-d0)/(z1-z0), -1):
        raise ValueError('Expected the saved Z-up / depth-down study-area transform.')
    depth = d0 + (centers[..., 2] - z0) * (d1 - d0) / (z1 - z0)
    # Explicit model selection: never silently inherit a different preprocessing
    # selector after the user requested the Valianatos reference model.
    if reference_velocity_model not in config:
        raise ValueError(f'The preprocessing YAML does not contain reference model {reference_velocity_model}.')
    model = config[reference_velocity_model]
    edges, velocity = np.asarray(model['depth_bin_edges_km']), np.asarray(model['Vp'])
    if (len(edges) != len(velocity)+1 or (np.diff(edges) <= 0).any()
            or not np.isfinite(velocity).all() or (velocity <= 0).any()
            or depth.min() < edges[0] or depth.max() > edges[-1]):
        raise ValueError('Reference P velocity model is invalid or does not cover voxel depths.')
    reference = 1. / velocity[np.minimum(np.searchsorted(edges[1:], depth, side='right'), len(velocity)-1)]
    low, high = float(bounds['minimum_factor']), float(bounds['maximum_factor'])
    if not (0 < low < 1 < high and np.isclose(low + high, 2)):
        raise ValueError('Symmetric positive slowness bounds are required so a=0 gives S_ref.')
    return Grid(centers, origin, spacing, depth, reference, low*reference, high*reference)


def read_arrivals(folder: Path, grid: Grid, max_spread_s: float = 3600.) -> tuple[list[Event], dict]:
    """Use station_p_arrival UTC + reliable flag, not origin time/window indices.

    Every stored boundaries event is inspected. No Fourier acceptance field is
    read. Duplicated station records are merged only when coordinates and UTC
    picks agree; conflicting duplicates are excluded rather than chosen silently.
    """
    events: list[Event] = []
    reasons: Counter = Counter()
    exclusions: list[dict] = []
    logger = logging.getLogger('arrival_inversion')
    started = time.monotonic()

    def exclude(event: str, station: str | None, reason: str) -> None:
        reasons[reason] += 1
        exclusions.append(dict(event=event, station=station, reason=reason))

    with h5py.File(folder / 'boundaries.hd5', 'r') as handle:
        statuses = handle['collections/boundaries/events']
        total_events = sum(len(group) for group in statuses.values())
        logger.info('Loading P arrivals: %s (%d events)', folder/'boundaries.hd5', total_events)
        seen_events = set()
        for status in sorted(statuses):
            for event_id, group in statuses[status].items():
                if event_id in seen_events:
                    raise ValueError(f'Duplicate event across boundaries statuses: {event_id}')
                seen_events.add(event_id)
                if len(seen_events) == 1 or len(seen_events) % 250 == 0:
                    logger.info('P arrivals: event %d/%d; accepted=%d; elapsed=%.1fs',
                                len(seen_events), total_events, len(events), time.monotonic()-started)
                if 'event.json' not in group:
                    exclude(event_id, None, 'missing_event_geometry'); continue
                doc = document(group['event.json'])
                values = doc['data']
                data = values.get(status, next(iter(values.values())))
                source = np.asarray(data.get('cart', []), dtype=float)
                if not grid.contains(source):
                    exclude(event_id, None, 'hypocenter_outside_grid_or_invalid'); continue
                stations: dict[str, tuple[np.ndarray, datetime, str]] = {}
                conflicts = set()
                for filename, dataset in group.items():
                    if filename == 'event.json':
                        continue
                    doc = document(dataset)
                    if doc.get('type') != 'station':
                        continue
                    payload = doc['data']
                    value = payload.get(status, next(iter(payload.values())))
                    sid = str(value.get('station', doc.get('station', filename)))
                    xyz = np.asarray(value.get('cart', []), dtype=float)
                    pick = value.get('station_p_arrival', {})
                    if pick.get('reliable') is not True:
                        exclude(event_id, sid, 'missing_or_unreliable_station_P_pick'); continue
                    if not grid.contains(xyz):
                        exclude(event_id, sid, 'station_outside_grid_or_invalid'); continue
                    try:
                        text = pick['time']
                        utc = datetime.fromisoformat(text.replace('Z', '+00:00'))
                        if utc.utcoffset() is None or utc.utcoffset().total_seconds() != 0:
                            raise ValueError('Not UTC')
                    except (ValueError, KeyError, TypeError, AttributeError):
                        exclude(event_id, sid, 'invalid_absolute_UTC_pick'); continue
                    if sid in stations:
                        previous = stations[sid]
                        if not np.allclose(previous[0], xyz, rtol=0, atol=1e-8) or previous[1] != utc:
                            conflicts.add(sid)
                            exclude(event_id, sid, 'conflicting_duplicate_station')
                        else:
                            reasons['identical_duplicate_station_merged'] += 1
                    else:
                        stations[sid] = (xyz, utc, text)
                for sid in conflicts:
                    stations.pop(sid, None)
                names = tuple(sorted(stations))
                if len(names) < 2:
                    exclude(event_id, None, 'fewer_than_two_reliable_in_domain_stations'); continue
                # Integer microsecond datetime subtraction avoids cancellation of Unix seconds.
                anchor = min(stations[sid][1] for sid in names)
                relative = np.array([(stations[sid][1] - anchor).total_seconds() for sid in names])
                if np.ptp(relative) > max_spread_s:
                    exclude(event_id, None, 'P_pick_UTC_spread_exceeds_limit'); continue
                i, j = np.triu_indices(len(names), 1)
                events.append(Event(event_id, source, names, np.asarray([stations[sid][0] for sid in names]),
                                    tuple(stations[sid][2] for sid in names), relative, i, j,
                                    relative[i]-relative[j]))
    if not events:
        raise ValueError('No events have at least two reliable UTC P picks inside the voxel domain.')
    logger.info('P arrivals loaded: %d/%d accepted events; %d pairs; elapsed=%.1fs',
                len(events), total_events, sum(e.n_pairs for e in events), time.monotonic()-started)
    audit = dict(input_events=len(seen_events), accepted_events=len(events), counts=dict(reasons),
                 exclusions=exclusions, time_reference='absolute UTC P picks; differences only',
                 pair_dependence='Pairs of the same event are correlated; default weighting is equal per event.',
                 physical_depth_source='YAML local-Z to geographic-depth transform, not document nesting depth')
    return sorted(events, key=lambda e: e.id), audit


def spatial_order(events: list[Event], seed: int) -> list[str]:
    """Deterministically interleave shuffled spatial bins (4 bins per axis)."""
    rng = np.random.default_rng(seed)
    xyz = np.asarray([e.source for e in events])
    bins = np.minimum(3, ((xyz-xyz.min(0))/np.maximum(np.ptp(xyz, axis=0), 1e-12)*4).astype(int))
    groups: dict[tuple, list[str]] = defaultdict(list)
    for event, key in zip(events, bins):
        groups[tuple(key)].append(event.id)
    keys = sorted(groups)
    rng.shuffle(keys)
    for key in keys:
        rng.shuffle(groups[key])
    result = []
    while any(groups.values()):
        for key in keys:
            if groups[key]:
                result.append(groups[key].pop())
    return result


def split_events(folder: Path, events: list[Event], seed: int, pilot_fraction: float) -> tuple[dict, dict]:
    """Preserve published memberships; extend to arrival-only events, without filtering them out."""
    names = ('training', 'validation', 'test')
    ids = {e.id for e in events}
    splits = {name: [] for name in names}
    preserved_pilot: set[str] = set()
    split_file = next((folder / n for n in ('tensor_data.hd5', 'tensor_data.hdf5') if (folder/n).exists()), None)
    if split_file:
        with h5py.File(split_file, 'r') as handle:
            for name in names:
                if name+'_set' in handle:
                    splits[name] = sorted(ids.intersection(handle[name+'_set'].keys()))
            if 'pilot_training_set' in handle:
                preserved_pilot = ids.intersection(handle['pilot_training_set'].keys())
    assigned = [event for values in splits.values() for event in values]
    if len(assigned) != len(set(assigned)):
        raise ValueError('Published dataset splits overlap by event.')
    preserved = {name: len(splits[name]) for name in names}
    missing = ids - set(assigned)
    n = len(events)
    # Targets are approximate if immutable preexisting memberships exceed quotas.
    targets = np.array([n - 2*round(.1*n), round(.1*n), round(.1*n)])
    counts = np.array([len(splits[name]) for name in names])
    for eid in spatial_order([e for e in events if e.id in missing], seed) if missing else []:
        deficit = targets-counts
        choice = int(np.argmax(deficit/np.maximum(targets, 1)))
        splits[names[choice]].append(eid)
        counts[choice] += 1
    if min(map(len, splits.values())) == 0:
        raise ValueError('Training, validation and test each require at least one eligible event.')
    train_ids = set(splits['training'])
    if not 0 < pilot_fraction <= 1:
        raise ValueError('pilot_fraction must be in (0,1].')
    target_pilot = max(1, round(pilot_fraction*len(train_ids)))
    pilot = sorted(preserved_pilot.intersection(train_ids))
    remaining = [e for e in events if e.id in train_ids and e.id not in pilot]
    if len(pilot) > target_pilot:
        pilot = spatial_order([e for e in events if e.id in pilot], seed)[:target_pilot]
    pilot.extend(spatial_order(remaining, seed+1)[:target_pilot-len(pilot)] if remaining else [])
    splits['pilot'] = pilot
    for name in splits:
        splits[name] = sorted(splits[name])
    report = dict(published_split_source=str(split_file) if split_file else None,
                  preserved_event_counts=preserved, additional_arrival_events=len(missing),
                  policy='Preserve existing assignments; spatially distribute additional reliable-arrival events to 80/10/10. No spectral filtering.',
                  pilot_policy='Preserve eligible published pilot IDs and spatially extend to 10% of training.')
    return splits, report


def dataset_counts(events: list[Event]) -> dict:
    """Counts distinguish station picks from their correlated pair differences."""
    return dict(events=len(events), unique_stations=len({s for e in events for s in e.stations}),
                station_observations=sum(len(e.stations) for e in events),
                pair_observations=sum(e.n_pairs for e in events))
