"""Immutable observations, fixed original bounds and truth-free start selection."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import json

import h5py
import numpy as np

from Verification_1.data import load_inputs, Problem
from Verification_1.geometry import Region, sha256
from Verification_1.comparison.lbfgsb import SourceMap


@dataclass(frozen=True)
class KnownData:
    grid: object
    event_ids: tuple[str, ...]
    station_ids: tuple[str, ...]
    stations: np.ndarray
    initial: np.ndarray
    observed: dict[int, np.ndarray]
    regions: dict[int, tuple[Region, ...]]
    velocity_bounds: tuple[float, float]
    initial_velocity: float
    input_sha256: str

    def problem(self, noise: int) -> Problem:
        return Problem(self.event_ids, self.station_ids, self.stations, self.observed[noise],
                       self.initial, self.regions[noise])


def load_known(source: Path) -> KnownData:
    """Use the ACTUAL stored bounds, not bounds recomputed after station removal."""
    import yaml
    config = yaml.safe_load((source / 'configuration.yaml').read_text())
    path = source / 'synthetic_inputs.hd5'
    grid, saved = load_inputs(path)
    regions = {}
    with h5py.File(path, 'r') as handle:
        for noise in config['noise_ms']:
            g = handle[f'noise_{noise:03d}_ms/bounds']
            regions[noise] = tuple(Region(g['center'][i], float(g['radius'][i]), g['lower'][i], g['upper'][i],
                                          float(g['time_lower'][i]), float(g['time_upper'][i])) for i in range(100))
    # Truth is deliberately not retained by KnownData or passed to optimization.
    return KnownData(grid, tuple(f'E{i+1:03d}' for i in range(100)), tuple(f'S{i+1:02d}' for i in range(10)),
                     saved.stations, saved.initial, saved.observations, regions,
                     tuple(config['search']['velocity_bounds_km_s']), config['search']['initial_velocity_km_s'], sha256(path))


def load_truth(source: Path) -> np.ndarray:
    """Separate post-fit evaluation interface."""
    with h5py.File(source / 'synthetic_inputs.hd5', 'r') as handle:
        return handle['truth/hypotheses'][:]


def station_order(stations: np.ndarray, geometry: str, seed: int) -> np.ndarray:
    """Nested known-station subsets: farthest-point spread or nearest cluster."""
    rng = np.random.default_rng(seed)
    distance = np.linalg.norm(stations[:, None] - stations[None], axis=2)
    tie = rng.permutation(len(stations)).tolist()
    if geometry == 'clustered':
        center = tie[0]
        return np.asarray(sorted(range(len(stations)), key=lambda j: (distance[center, j], tie.index(j))))
    if geometry != 'spread':
        raise ValueError('Unknown station geometry')
    tied = np.argwhere(np.triu(distance>=distance.max()-1e-10,k=1))
    pair = tied[rng.integers(len(tied))]
    chosen = [int(pair[0]), int(pair[1])]
    while len(chosen) < len(stations):
        remaining = [j for j in tie if j not in chosen]
        chosen.append(max(remaining, key=lambda j: float(distance[j, chosen].min())))
    return np.asarray(chosen)


def make_cases(known: KnownData, config: dict) -> list[dict]:
    """Station identities/counts use only geometry and the declared seed."""
    cases = []
    variable = np.resize(np.arange(2, 11), 100)
    np.random.default_rng(config['seed'] + 100).shuffle(variable)
    for geometry in config['geometries']:
        ordering = station_order(known.stations, geometry, config['seed'])
        for count in config['station_counts']:
            # Ten available stations define one identical geometry. Avoid
            # duplicating the same twenty experiments under another label.
            if count == 10 and geometry != config['geometries'][0]:
                continue
            counts = variable.copy() if count == 'variable' else np.full(100, int(count))
            mask = np.zeros((100, 10), dtype=bool)
            for event in range(100):
                order = (station_order(known.stations, geometry, config['seed'] + event + 1)
                         if count == 'variable' else ordering)
                mask[event, order[:counts[event]]] = True
            stations = known.stations[np.any(mask, axis=0)]
            aperture = np.linalg.norm(stations[:, None] - stations[None], axis=2).max()
            cases.append(dict(id=f'{geometry}_{count}', geometry=geometry, station_count=count,
                              mask=mask, counts=counts, observations=int(mask.sum()),
                              available_station_aperture_km=float(aperture)))
    return cases


def make_initializations(known: KnownData, config: dict) -> tuple[dict[int, np.ndarray], np.ndarray]:
    """Twenty independent starts, identical physically across noise/subset cases.

    Time starts use the intersection of the ORIGINAL five intervals, without
    narrowing any optimization interval. No synthetic true value is consulted.
    """
    count = config['starts']
    if count < 20:
        raise ValueError('Verification_2 requires at least twenty independent starts')
    noises = config['noise_ms'];reference = SourceMap(known.problem(noises[0]))
    early = np.max([[r.time_lower for r in known.regions[n]] for n in noises], axis=0)
    late = np.min([[r.time_upper for r in known.regions[n]] for n in noises], axis=0)
    if (early >= late).any():
        raise ValueError('The original time windows have no common initialization interval')
    physical = np.empty((count, 100, 4));velocities = np.empty(count)
    seeds = np.random.SeedSequence(config['seed']).spawn(count)
    for i, seed in enumerate(seeds):
        rng = np.random.default_rng(seed)
        cube = rng.uniform(-config['initialization']['cube_half_width'], config['initialization']['cube_half_width'], (100, 3))
        xyz, _ = reference.coordinates(cube)
        physical[i, :, :3] = xyz
        fraction = config['initialization']['time_intersection_fraction']
        physical[i, :, 3] = .5 * (early + late) + rng.uniform(-fraction, fraction, 100) * .5 * (late - early)
        velocities[i] = rng.uniform(*known.velocity_bounds)
    if config['initialization']['include_catalog_control']:
        physical[0] = known.initial
        velocities[0] = known.initial_velocity
    # Keep the SAME cube starts; only the interval parameterization changes.
    latents = {}
    for noise in noises:
        mapping = SourceMap(known.problem(noise));array = np.zeros((count, 401))
        for i, seed in enumerate(seeds):
            rng = np.random.default_rng(seed)
            array[i, :-1].reshape(100, 4)[:, :3] = rng.uniform(-config['initialization']['cube_half_width'], config['initialization']['cube_half_width'], (100, 3))
            array[i, :-1].reshape(100, 4)[:, 3] = (physical[i, :, 3] - mapping.time_middle) / mapping.time_half
            array[i, -1] = velocities[i]
        if config['initialization']['include_catalog_control']:
            array[0, :-1].reshape(100, 4)[:, :3] = 0.
        for i in range(count):
            reconstructed, _ = mapping.decode(array[i])
            np.testing.assert_allclose(reconstructed, physical[i], rtol=0, atol=1e-12)
        latents[noise] = array
    return latents, physical


def save_design(path: Path, known: KnownData, cases: list[dict], initializations: dict[int, np.ndarray],
                physical: np.ndarray, config: dict) -> None:
    """Freeze every subset/noise/initialization before the first optimization."""
    with h5py.File(path, 'w') as handle:
        handle.attrs.update(source_input_sha256=known.input_sha256, unknowns=401, trainable_velocity_parameters=1,
                            bounds_policy='unchanged full-ten-station Verification_1 bounds')
        handle.create_dataset('physical_initial_hypotheses', data=physical, compression='gzip')
        for noise, array in initializations.items():
            handle.create_dataset(f'initial_latents/noise_{noise:03d}_ms', data=array, compression='gzip')
        for case in cases:
            g = handle.create_group('cases/' + case['id'])
            g.create_dataset('mask', data=case['mask']);g.create_dataset('counts', data=case['counts'])
            g.attrs.update({k: v for k, v in case.items() if k not in ('mask', 'counts')})
        handle.attrs['noise_ms'] = json.dumps(config['noise_ms'])
