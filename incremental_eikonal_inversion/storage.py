"""Atomic HDF5 checkpoints, explicit provenance and bounded forward-cache persistence."""
from __future__ import annotations

from datetime import datetime
import hashlib
import json
from pathlib import Path
import h5py
import numpy as np
from .data import Hypothesis
from .state import ModelState, Ray
from .eikonal import Field


def input_id(config: dict) -> str:
    """Detect changed source archives on resume without reading or rewriting them."""
    sources = [Path(config['preprocessing']) / n for n in ('boundaries.hd5', 'voxel_info.hd5', 'config.yaml')]
    sources.append(Path(config['splits_file']))
    values = [(str(p.resolve()), p.stat().st_size, p.stat().st_mtime_ns) for p in sources]
    return hashlib.sha256(json.dumps(values).encode()).hexdigest()


def create_run(config: dict, prefix: str = 'INCREMENTAL') -> Path:
    root = Path(config['output_root']); root.mkdir(parents=True, exist_ok=True)
    name = datetime.now().strftime('%Y_%m_%d_%H_%M_%S')+'_'+prefix
    folder = root/name
    if folder.exists():
        folder = root/(datetime.now().strftime('%Y_%m_%d_%H_%M_%S_%f')+'_'+prefix)
    folder.mkdir()
    return folder


def save(path: Path, state: ModelState, config: dict, metadata: dict, solver=None) -> None:
    """Write then atomically replace; a repeated save never adds ray contributions."""
    state.validate()
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp.hd5')
    with h5py.File(temporary, 'w') as h:
        h.attrs.update(schema=3, averaging_mode=state.mode,spatial_smoothing=json.dumps(state.smoothing),config_id=config['config_id'], metadata=json.dumps(metadata), version=state.version,
                       distance_unit='km',time_unit='s',velocity_unit='km/s',slowness_unit='s/km',
                       axes='X east, Y north, Z up')
        grid = h.create_group('grid')
        for key in ('centers', 'origin', 'spacing', 'depth', 'reference', 'minimum', 'maximum'):
            grid.create_dataset(key, data=getattr(state.grid, key))
        g = h.create_group('model')
        for key in ('a', 'a_data', 'a_neighbors', 'ever_traversed', 'A', 'W', 'N', 'cell_version'):
            g.create_dataset(key, data=getattr(state, key), compression='gzip')
        slow = state.slowness
        for key, value in dict(slowness=slow, velocity=1/slow,
                               slowness_change_percent=100*(slow/state.grid.reference-1),
                               velocity_change_percent=100*(state.grid.reference/slow-1)).items():
            g.create_dataset(key, data=value, compression='gzip')
        group = h.create_group('rays')
        for i, ray in enumerate(state.rays.values()):
            r = group.create_group(str(i))
            r.attrs.update(event_id=ray.event_id, station_id=ray.station_id, contribution=ray.contribution,
                           travel_time=ray.travel_time, residual=ray.residual, model_version=ray.model_version)
            ids = np.asarray(list(ray.lengths), dtype=np.int64)
            r.create_dataset('voxel_ids', data=ids)
            r.create_dataset('lengths_km', data=[ray.lengths[int(c)] for c in ids])
            r.create_dataset('weighted_contributions',data=[ray.weighted_contributions[int(c)] for c in ids])
            r.create_dataset('sampled_slowness', data=[ray.sampled_slowness.get(int(c), np.nan) for c in ids])
            r.create_dataset('path', data=ray.path)
        group = h.create_group('events')
        for i, (eid, hypothesis) in enumerate(state.hypotheses.items()):
            e = group.create_group(str(i)); e.attrs.update(event_id=eid, t0=hypothesis.t0,
                                                          reprocessings=state.reprocessings.get(eid, 0))
            e.create_dataset('xyz', data=hypothesis.xyz)
        if solver is not None:
            h.attrs['solver_stats'] = json.dumps(solver.stats)
            group = h.create_group('time_cache')
            for i, field in enumerate(solver.cache.values()):
                f = group.create_group(str(i))
                f.attrs.update(key=field.key, mode=field.mode, reason=field.reason, wall_s=field.wall_s)
                for key in ('times', 'nodal_slowness', 'parents', 'source', 'recomputed'):
                    f.create_dataset(key, data=getattr(field, key), compression='gzip')
        h.flush()
    temporary.replace(path)


def load(path: Path, grid, config: dict, solver=None) -> tuple[ModelState, dict]:
    """Restore means by membership, then compare with the stored aggregate arrays."""
    state = ModelState(grid,config)
    with h5py.File(path, 'r') as h:
        if h.attrs['config_id'] != config['config_id']:
            raise ValueError('Checkpoint configuration ID differs')
        if h.attrs.get('averaging_mode','arithmetic')!=state.mode:
            raise ValueError('Checkpoint averaging mode differs; no silent conversion of an active run')
        if 'spatial_smoothing' in h.attrs and json.loads(h.attrs['spatial_smoothing'])!=state.smoothing:
            raise ValueError('Checkpoint spatial smoothing configuration differs')
        if 'ever_traversed' in h['model']:
            state.ever_traversed=h['model/ever_traversed'][:].astype(bool)
        elif state.smoothing['enabled']:
            raise ValueError('Smoothing checkpoint lacks traversal history')
        for key in ('centers', 'origin', 'spacing', 'depth', 'reference', 'minimum', 'maximum'):
            if not np.array_equal(h['grid'][key][:], getattr(grid, key)):
                raise ValueError(f'Checkpoint grid {key} differs')
        tx = state.transaction()
        for r in h['rays'].values():
            a = r.attrs; ids = r['voxel_ids'][:]
            slow = r['sampled_slowness'][:]
            ray = Ray(a['event_id'], a['station_id'], a['contribution'], r['path'][:],
                      dict(zip(ids.tolist(), r['lengths_km'][:].tolist())), a['travel_time'], a['residual'],
                      a['model_version'], dict(zip(ids.tolist(), slow.tolist())) if np.isfinite(slow).all() else {})
            if 'weighted_contributions' in r and not np.allclose(r['weighted_contributions'][:],
                    [ray.weighted_contributions[int(c)] for c in ids],rtol=0,atol=state.aggregate_atol):
                raise ValueError('Corrupt stored weighted ray contribution')
            tx.replace_ray(ray)
        for e in h['events'].values():
            eid = e.attrs['event_id']
            tx.hypotheses[eid] = Hypothesis(e['xyz'][:], float(e.attrs['t0']))
            state.reprocessings[eid] = int(e.attrs['reprocessings'])
        tx.commit()
        for key in ('a', 'a_data', 'a_neighbors', 'A', 'N', 'W'):
            if key in ('W','a_data','a_neighbors') and key not in h['model']:continue
            if not np.allclose(getattr(state, key), h['model'][key][:], rtol=0, atol=1e-12):
                raise ValueError(f'Corrupt stored aggregate {key}')
        state.version = int(h.attrs['version']); state.cell_version = h['model/cell_version'][:]
        metadata = json.loads(h.attrs['metadata'])
        if solver is not None and 'time_cache' in h:
            solver.cache.clear()
            for name in sorted(h['time_cache'], key=int):
                if len(solver.cache) >= solver.settings['cache_entries']:
                    break
                f = h['time_cache'][name]; a = f.attrs
                arrays = [f[k][:] for k in ('times', 'nodal_slowness', 'parents', 'source', 'recomputed')]
                key = hashlib.sha256(arrays[1].tobytes()+arrays[3].tobytes()).hexdigest()
                if key != a['key']:
                    raise ValueError('Corrupt time cache model/source hash')
                for array in arrays:
                    array.setflags(write=False)
                solver.cache[key] = Field(*arrays[:3], arrays[3], key, a['mode'], arrays[4], a['wall_s'], a['reason'])
            solver.stats.update(json.loads(h.attrs['solver_stats']))
    state.validate()
    return state, metadata
