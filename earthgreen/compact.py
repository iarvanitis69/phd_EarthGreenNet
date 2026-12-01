"""Read the public tensor_data.hd5 contract without preprocessing state archives."""
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np
import yaml


SET_GROUPS = dict(training='training_set', validation='validation_set', test='test_set', pilot='pilot_training_set')


def compact_splits(archive):
    splits, seen = {}, set()
    all_events = set(archive['events'])
    for key in ('training', 'validation', 'test'):
        group = SET_GROUPS[key]
        if group not in archive:
            raise ValueError(f'Missing published {group}')
        names = set(archive[group])
        if not names or names - all_events or names & seen:
            raise ValueError(f'Invalid or overlapping published {group}')
        splits[key] = sorted(names)
        seen.update(names)
    if seen != all_events:
        raise ValueError('Published splits do not cover the event population')
    if 'pilot_training_set' in archive:
        pilot = set(archive['pilot_training_set'])
        if not pilot or not pilot <= set(splits['training']):
            raise ValueError('Pilot must be a nonempty subset of training')
        splits['pilot'] = sorted(pilot)
    return splits


@dataclass
class TensorDataset:
    rays: list
    voxel_ids: list
    voxel_indices: np.ndarray
    voxel_depth_km: np.ndarray
    edges: np.ndarray
    splits: dict
    selected_events: list


def load_tensor_data(path, *, set_name='training', event_ids=None, max_events=None):
    """Default to published training events; keep one stable global geometry map.

    Phase arrays are read only for selected events. Geometry from all events fixes
    parameter identity across training/validation/test, without fitting held-out phases.
    Ray observations belong to individual saved pairs, never recombined across pairs.
    """
    from .data import Ray
    if max_events is not None and max_events < 1:
        raise ValueError('max_events must be positive')
    with h5py.File(path, 'r') as archive:
        if archive.attrs.get('format') != 'earthgreen_phase_only_inputs_v1':
            raise ValueError('Unsupported tensor_data format')
        splits = compact_splits(archive)
        if event_ids is not None:
            names = sorted(set(event_ids))
        elif set_name == 'all':
            names = sorted(archive['events'])
        elif set_name in splits:
            names = splits[set_name]
        else:
            raise ValueError(f'Unknown tensor set: {set_name}')
        if set(names) - set(archive['events']):
            raise ValueError('Requested events missing from tensor_data')
        if max_events is not None:
            names = names[:max_events]
        # Index identity is independent of the selected observation split.
        depth_map, geometry = {}, {}
        for event_name, event in archive['events'].items():
            geometry[event_name] = {}
            for station, group in event.items():
                if station == 'station_pairs':
                    continue
                indices = group['voxel_id'][:]
                depths, lengths = group['voxel_depth_km'][:], group['Lk'][:]
                if (indices.ndim != 2 or indices.shape[1] != 3 or indices.dtype.kind not in 'iu'
                        or len(indices) == 0 or (indices < 0).any()
                        or depths.shape != (len(indices),) or lengths.shape != depths.shape
                        or not np.isfinite(depths).all() or not np.isfinite(lengths).all()
                        or (lengths < 0).any() or lengths.sum() <= 0):
                    raise ValueError(f'{group.name}: invalid voxel geometry')
                keys = [tuple(map(int, row)) for row in indices]
                for key, depth in zip(keys, depths):
                    if key in depth_map and not np.isclose(depth_map[key], depth, rtol=0, atol=1e-8):
                        raise ValueError(f'Conflicting stored depth for voxel {key}')
                    depth_map[key] = float(depth)
                geometry[event_name][station] = (keys, lengths.astype(np.float64))
        keys = sorted(depth_map)
        if not keys:
            raise ValueError('No voxel geometry in tensor_data')
        mapping = {key: i for i, key in enumerate(keys)}
        edges = []
        for key, index in mapping.items():
            for axis in range(3):
                for step in (-1, 1):
                    neighbor = list(key)
                    neighbor[axis] += step
                    if tuple(neighbor) in mapping:
                        edges.append((index, mapping[tuple(neighbor)]))
        rays = []
        for event_name in names:
            event = archive['events'][event_name]
            if 'station_pairs' not in event or not len(event['station_pairs']):
                raise ValueError(f'{event.name}: no approved station pairs')
            seen_pairs = set()
            for label, group in event['station_pairs'].items():
                stations = label.split('__')
                if (len(stations) != 2 or stations[0] == stations[1]
                        or any(name not in geometry[event_name] for name in stations)):
                    raise ValueError(f'{group.name}: invalid station pair')
                pair_key = tuple(sorted(stations))
                if pair_key in seen_pairs:
                    raise ValueError(f'{group.name}: duplicate unordered pair')
                seen_pairs.add(pair_key)
                freqs = group['common_accepted_freqs_of_pair'][:].astype(np.float64)
                phases = (group['D_phase1'][:], group['D_phase2'][:])
                if (freqs.ndim != 1 or not len(freqs) or not np.isfinite(freqs).all()
                        or (freqs <= 0).any() or (np.diff(freqs) <= 0).any()):
                    raise ValueError(f'{group.name}: invalid accepted frequencies')
                record = {pair_key: dict(freqs=freqs, source=group.name, reference_ns=None)}
                for station, phase in zip(stations, phases):
                    if (phase.shape != freqs.shape or not np.isfinite(phase).all()
                            or not np.allclose(abs(phase), 1)):
                        raise ValueError(f'{group.name}: invalid normalized phase')
                    voxel_keys, lengths = geometry[event_name][station]
                    rays.append(Ray(event_name, station, np.asarray([mapping[k] for k in voxel_keys], dtype=np.int64),
                                    lengths, freqs, phase.astype(np.complex128), np.ones(len(freqs), dtype=bool),
                                    None, 'HHL', record, group.name))
    if not rays:
        raise ValueError('No selected tensor observations')
    return TensorDataset(rays, [','.join(map(str, key)) for key in keys], np.asarray(keys, dtype=np.int64),
                         np.asarray([depth_map[key] for key in keys]),
                         np.asarray(edges, dtype=np.int64).reshape(-1, 2), splits, names)


def physical_centers(dataset, config_path):
    """Compatibility XYZ output from grid configuration, checked against stored depth.

    The archive supplies indices/depths, not physical x/y centers. Never label
    dimensionless indices as km. Direct load_tensor_data needs no external config.
    """
    config = yaml.safe_load(Path(config_path).read_text())
    k = config['k']
    if not isinstance(k, int) or isinstance(k, bool) or k <= 0:
        raise ValueError('Grid k must be a positive integer')
    corners = config['STUDY_AREA']['corners']
    def local(value):
        if isinstance(value, dict):
            return [value.get(axis + '_km', value.get(axis)) for axis in ('x', 'y', 'z')]
        return value
    coords = np.asarray([local(value['local']) for value in corners.values()], dtype=float)
    low, high = coords.min(axis=0), coords.max(axis=0)
    shape = np.array([4*k, 4*k, k])
    if not np.isfinite(coords).all() or (high <= low).any() or (dataset.voxel_indices >= shape).any():
        raise ValueError('Tensor indices do not fit configured voxel grid')
    xyz = low + (dataset.voxel_indices + .5) * (high - low) / shape
    bottom, top = corners['bottom_SW'], corners['top_SW']
    z0, z1 = local(bottom['local'])[2], local(top['local'])[2]
    depth = bottom['geo'][2] + (xyz[:, 2]-z0)/(z1-z0)*(top['geo'][2]-bottom['geo'][2])
    if not np.allclose(depth, dataset.voxel_depth_km, rtol=0, atol=1e-7):
        raise ValueError('Stored voxel depths disagree with configured study-area grid')
    return xyz
