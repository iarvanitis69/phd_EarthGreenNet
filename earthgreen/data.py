"""Read native arrays directly from the preprocessing HDF5, without extraction."""
from dataclasses import dataclass
from itertools import combinations
import warnings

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
    reference_ns: int
    component: str


def load_rays(path, max_events=None):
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
        if max_events is not None:
            names = names[:max_events]
        for event in names:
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
                                int(g.attrs['time_reference_ns']), str(g.attrs['phase_component'])))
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
    for first, second in combinations(rays, 2):
        if first.event != second.event:
            raise ValueError('station_pairs expects rays from a single event.')
        if first.component != second.component:
            continue
        if first.reference_ns != second.reference_ns:
            raise ValueError('Station phases have different time references.')
        _, i, j = np.intersect1d(first.frequencies, second.frequencies, return_indices=True)
        valid = first.mask[i] & second.mask[j]
        i, j = i[valid], j[valid]
        if len(i):
            yield first, second, i, j
