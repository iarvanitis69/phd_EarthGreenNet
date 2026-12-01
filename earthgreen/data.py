"""Read native arrays directly from the preprocessing HDF5, without extraction."""
from dataclasses import dataclass
from itertools import combinations
import warnings
import json
from pathlib import Path

import h5py
import numpy as np


@dataclass
class Ray:
    event: str
    station: str
    indices: np.ndarray
    lengths: np.ndarray
    frequencies: np.ndarray
    phase: np.ndarray
    mask: np.ndarray
    reference_ns: int | None
    component: str
    pair_frequency_records: dict | None = None
    pair_token: str | None = None


def read_pair_frequency_records(event):
    records = {}
    if 'station_pairs' not in event:
        return records
    for group in event['station_pairs'].values():
        common = group['common_freqs'][:]
        valid = group['valid_frequency_mask'][:]
        if (common.ndim != 1 or valid.shape != common.shape or valid.dtype.kind != 'b'
                or not np.isfinite(common).all() or (np.diff(common) <= 0).any()):
            raise ValueError(f'{group.name}: invalid common frequency axis/mask')
        selected = common[valid]
        if not np.array_equal(group['freqs'][:], selected):
            raise ValueError(f'{group.name}: freqs != common_freqs[valid_frequency_mask]')
        first, second = str(group.attrs['station_1']), str(group.attrs['station_2'])
        key = tuple(sorted((first, second)))
        if first == second or key in records:
            raise ValueError(f'{group.name}: duplicate or invalid station pair')
        records[key] = dict(freqs=selected, source=group.name,
                            reference_ns=int(group.attrs['time_reference_ns']))
    return records


def load_event_splits(path):
    """Read the event IDs published by create_input_tensor_files."""
    stage = 'create_input_tensor_files'
    with h5py.File(path, 'r') as archive:
        if archive.attrs.get('format') == 'earthgreen_phase_only_inputs_v1':
            from .compact import compact_splits
            return compact_splits(archive)
        for name in (f'collections/{stage}/metrics/metrics.json',
                     f'collections/{stage}_metadata/records/metadata/{stage}.json',
                     f'collections/{stage}_metadata/metrics/metrics.json'):
            if name in archive:
                text = archive[name].asstr()[()]
                if isinstance(text, np.ndarray):
                    text = '\n'.join(text.tolist())
                document = json.loads(text)
                report = document.get('header', document).get('dataset_split')
                if report is not None:
                    break
        else:
            raise ValueError(f'{path}: missing preprocessing dataset_split in the HDF5 stage metadata')
    splits, seen = {}, set()
    for name in ('training', 'validation', 'test'):
        ids = report.get('sets', {}).get(name, {}).get('event_ids')
        if not isinstance(ids, list) or not ids or any(not isinstance(i, str) or not i for i in ids):
            raise ValueError(f'{name} requires a nonempty list of event IDs')
        if len(set(ids)) != len(ids) or seen.intersection(ids):
            raise ValueError(f'Duplicate or overlapping event IDs in {name}')
        splits[name] = sorted(ids)
        seen.update(ids)
    return splits


def load_rays(path, max_events=None, *, event_ids=None, set_name='training', geometry_config=None):
    with h5py.File(path, 'r') as archive:
        compact = archive.attrs.get('format') == 'earthgreen_phase_only_inputs_v1'
    if compact:
        from .compact import load_tensor_data, physical_centers
        dataset = load_tensor_data(path, set_name=set_name, event_ids=event_ids, max_events=max_events)
        config = geometry_config or Path(path).parent / 'config.yaml'
        return dataset.rays, dataset.voxel_ids, physical_centers(dataset, config), dataset.edges
    if max_events is not None and max_events < 1:
        raise ValueError('max_events must be positive.')
    voxel_map, coordinates, rays = {}, [], []
    missing_phase = 0
    with h5py.File(path, 'r') as f:
        roots = list(f['files'])
        if len(roots) != 1:
            raise ValueError('Expected one preprocessing run under /files.')
        events = f['files'][roots[0]]
        included = f['collections/create_input_tensor_files/events/included']
        names = sorted(set(events) & set(included))
        if event_ids is not None:
            missing = set(event_ids).difference(names)
            if missing:
                raise ValueError(f'Split events missing from included HDF5 rays: {sorted(missing)}')
            names = sorted(set(event_ids))
        if max_events is not None:
            names = names[:max_events]
        for event in names:
            pair_records = read_pair_frequency_records(events[event])
            for station in sorted(events[event]):
                if station + '.json' not in included[event]:
                    continue
                group = events[event][station]
                name = station + '_FNN.npz'
                if name not in group:
                    continue
                g = group[name]
                if g.attrs.get('status') != 'complete':
                    continue
                if not g.attrs.get('phase_available', False):
                    missing_phase += 1
                    continue
                for key, expected in [('coordinate_frame', 'study_area_cartesian'),
                                      ('coordinate_units', 'km'), ('Lk_units', 'km'),
                                      ('frequency_units', 'Hz'),
                                      ('fft_phase_rule', 'common_utc_reference_rfft_v2')]:
                    if g.attrs.get(key) != expected:
                        raise ValueError(f'{g.name}: unexpected {key}')
                ids = g['voxel_id'].asstr()[:]
                xyz, lengths = g['tensor'][:], g['Lk'][:]
                freqs, phase = g['freqs'][:], g['D_phase'][:]
                mask = g['phase_defined_mask'][:] & g['fnn_frequency_mask'][:]
                if xyz.shape != (len(ids), 3) or lengths.shape != (len(ids),):
                    raise ValueError(f'{g.name}: inconsistent ray dimensions')
                if not (freqs.ndim == 1 and freqs.shape == phase.shape == mask.shape):
                    raise ValueError(f'{g.name}: inconsistent frequency dimensions')
                if (not np.isfinite(xyz).all() or not np.isfinite(lengths).all()
                        or (lengths < 0).any() or lengths.sum() <= 0):
                    raise ValueError(f'{g.name}: invalid ray geometry')
                if not np.isfinite(freqs).all() or (np.diff(freqs) <= 0).any():
                    raise ValueError(f'{g.name}: frequencies must be finite and strictly increasing')
                if not np.isfinite(phase[mask]).all() or not np.allclose(abs(phase[mask]), 1):
                    raise ValueError(f'{g.name}: expected normalized D_phase')
                indices = []
                for key, point in zip(ids, xyz):
                    if key not in voxel_map:
                        voxel_map[key] = len(coordinates)
                        coordinates.append(point)
                    i = voxel_map[key]
                    if not np.allclose(coordinates[i], point, rtol=0, atol=1e-5):
                        raise ValueError(f'Conflicting coordinates for voxel {key}')
                    indices.append(i)
                rays.append(Ray(event, station, np.asarray(indices, dtype=np.int64),
                                lengths, freqs, phase, mask & (freqs > 0),
                                int(g.attrs['time_reference_ns']), str(g.attrs['phase_component']), pair_records))
    if not rays:
        raise ValueError('No included, complete rays found.')
    if missing_phase:
        warnings.warn(f'Skipped {missing_phase} rays marked phase_available=False.', stacklevel=2)
    # Directed six-neighbor stencil, matching sum_k sum_{j in N(k)} in the diagram.
    edges = []
    grid = {tuple(map(int, key.split(','))): i for key, i in voxel_map.items()}
    for cell, i in grid.items():
        for axis in range(3):
            for step in (-1, 1):
                neighbor = list(cell)
                neighbor[axis] += step
                if tuple(neighbor) in grid:
                    edges.append((i, grid[tuple(neighbor)]))
    return rays, list(voxel_map), np.asarray(coordinates), np.asarray(edges, dtype=np.int64).reshape(-1, 2)


def station_pairs(rays):
    """Only pair stations in one event/component with a shared UTC reference."""
    candidates = combinations(rays, 2)
    if any(ray.pair_token is not None for ray in rays):
        groups = {}
        for ray in rays:
            if ray.pair_token is None:
                raise ValueError('Cannot mix compact pair observations with station-only rays')
            groups.setdefault(ray.pair_token, []).append(ray)
        if any(len(group) != 2 for group in groups.values()):
            raise ValueError('Each compact pair must contain exactly two station observations')
        candidates = groups.values()
    for first, second in candidates:
        if first.event != second.event:
            raise ValueError('station_pairs expects rays from a single event.')
        if first.component != second.component:
            continue
        if first.reference_ns != second.reference_ns:
            raise ValueError('Station phases have different time references.')
        if first.pair_frequency_records is not None:
            record = first.pair_frequency_records.get(tuple(sorted((first.station, second.station))))
            if record is None:
                continue  # No approved stored pair: never reconstruct an alternative set.
            if record['reference_ns'] != first.reference_ns:
                raise ValueError('Stored pair phases have a different UTC reference')
            selected = record['freqs']
            i = np.searchsorted(first.frequencies, selected)
            j = np.searchsorted(second.frequencies, selected)
            if (np.any(i >= len(first.frequencies)) or np.any(j >= len(second.frequencies))
                    or not np.array_equal(first.frequencies[i], selected)
                    or not np.array_equal(second.frequencies[j], selected)):
                raise ValueError('Stored pair frequencies missing from station phase axes')
        else:
            # Directly constructed synthetic Ray objects have no HDF5 selection.
            _, i, j = np.intersect1d(first.frequencies, second.frequencies, return_indices=True)
        valid = first.mask[i] & second.mask[j]
        i, j = i[valid], j[valid]
        if len(i):
            yield first, second, i, j
