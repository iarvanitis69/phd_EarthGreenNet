"""Synthetic generation is isolated from the truth-free inversion interface."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import json

import h5py
import numpy as np

from .geometry import Grid, Region, build_region


def arrivals(hypotheses: np.ndarray, stations: np.ndarray, velocity: float) -> np.ndarray:
    """Analytic first arrivals in a homogeneous isotropic medium; km and seconds."""
    h = np.atleast_2d(hypotheses)
    return h[:, 3, None] + np.linalg.norm(h[:, None, :3] - stations[None, :, :], axis=2) / velocity


@dataclass(frozen=True)
class Problem:
    """Only known stations, noisy observations, initial estimates and bounds."""
    event_ids: tuple[str, ...]
    station_ids: tuple[str, ...]
    stations: np.ndarray
    observed: np.ndarray
    initial: np.ndarray
    regions: tuple[Region, ...]


@dataclass(frozen=True)
class SyntheticData:
    truth: np.ndarray
    exact: np.ndarray
    initial: np.ndarray
    stations: np.ndarray
    observations: dict[int, np.ndarray]
    noise: dict[int, np.ndarray]


def generate(grid: Grid, config: dict) -> SyntheticData:
    """One fixed geometry; independent Gaussian picks for each nonzero noise level."""
    if config['stations'] != 10:
        raise ValueError('This verification geometry specifies exactly ten fixed stations')
    sequence = np.random.SeedSequence(config['seed'])
    streams = sequence.spawn(2 + len(config['noise_ms']))
    rng, estimate_rng = (np.random.default_rng(s) for s in streams[:2])
    # Ten surface stations spread across the original Cartesian study area.
    fractions = np.asarray([[.05, .05], [.50, .05], [.95, .05], [.05, .50], [.95, .50],
                            [.05, .95], [.50, .95], [.95, .95], [.33, .36], [.68, .64]])
    bottom = float(grid.depth.flat[0] + grid.centers[..., 2].flat[0])
    stations = np.column_stack((grid.origin[:2] + fractions * (grid.upper[:2] - grid.origin[:2]),
                               np.full(10, bottom)))
    lower, upper = grid.origin.copy(), grid.upper.copy()
    lower[2] = max(lower[2], bottom - config['depth_limits_km'][1])
    upper[2] = min(upper[2], bottom - config['depth_limits_km'][0])
    count = config['events']
    truth = np.empty((count, 4))
    truth[:, :3] = rng.uniform(lower + .07 * (upper - lower), upper - .07 * (upper - lower), (count, 3))
    truth[:, 3] = np.arange(count) * 30.0 + rng.uniform(0., 10., count)
    initial = truth.copy()
    initial[:, :3] += estimate_rng.uniform(-config['initial_estimates']['coordinate_half_width_km'],
                                          config['initial_estimates']['coordinate_half_width_km'], (count, 3))
    initial[:, 3] += estimate_rng.uniform(-config['initial_estimates']['origin_half_width_s'],
                                         config['initial_estimates']['origin_half_width_s'], count)
    exact = arrivals(truth, stations, config['true_velocity_km_s'])
    observations, noise = {}, {}
    for level, seed in zip(config['noise_ms'], streams[2:]):
        noise[level] = np.random.default_rng(seed).normal(0., level / 1000., exact.shape)
        observations[level] = exact + noise[level]
    return SyntheticData(truth, exact, initial, stations, observations, noise)


def make_problem(grid: Grid, data: SyntheticData, level: int, config: dict) -> Problem:
    """Truth never crosses this boundary into the optimization code."""
    regions = tuple(build_region(grid, initial, data.stations, obs, config)
                    for initial, obs in zip(data.initial, data.observations[level]))
    return Problem(tuple(f'E{i+1:03d}' for i in range(len(data.initial))),
                   tuple(f'S{i+1:02d}' for i in range(len(data.stations))), data.stations.copy(),
                   data.observations[level].copy(), data.initial.copy(), regions)


def save_inputs(path: Path, grid: Grid, data: SyntheticData, config: dict) -> None:
    """Archive original I/J/K, dense constant truth and every independent noise draw."""
    with h5py.File(path, 'w') as handle:
        for key in ('centers', 'origin', 'upper', 'spacing', 'depth'):
            handle.create_dataset('grid/' + key, data=getattr(grid, key), compression='gzip')
        indices = np.stack(np.meshgrid(*[np.arange(n) for n in grid.shape], indexing='ij'), axis=-1)
        handle.create_dataset('grid/indices_IJK', data=indices, compression='gzip')
        handle.create_dataset('truth/hypotheses', data=data.truth)
        handle.create_dataset('truth/exact_arrivals_s', data=data.exact)
        handle.create_dataset('truth/velocity_km_s', data=np.full(grid.shape, config['true_velocity_km_s']), compression='gzip')
        handle.create_dataset('truth/slowness_s_km', data=np.full(grid.shape, 1 / config['true_velocity_km_s']), compression='gzip')
        handle.create_dataset('initial_hypotheses', data=data.initial)
        handle.create_dataset('stations/coordinates_km', data=data.stations)
        for level in config['noise_ms']:
            group = handle.create_group(f'noise_{level:03d}_ms')
            group.create_dataset('observed_arrivals_s', data=data.observations[level])
            group.create_dataset('added_noise_s', data=data.noise[level])
            problem = make_problem(grid, data, level, config)
            for key, values in dict(center=[r.center for r in problem.regions], radius=[r.radius for r in problem.regions],
                                    lower=[r.lower for r in problem.regions], upper=[r.upper for r in problem.regions],
                                    time_lower=[r.time_lower for r in problem.regions], time_upper=[r.time_upper for r in problem.regions]).items():
                group.create_dataset('bounds/' + key, data=values)
        handle.attrs.update(axes=grid.audit['axes'], velocity_unit='km/s', slowness_unit='s/km', time_unit='s',
                            distance_unit='km', grid_audit=json.dumps(grid.audit), unknowns=4 * len(data.truth) + 1,
                            measurements=data.exact.size, independent_velocity_parameters=1)


def load_inputs(path: Path) -> tuple[Grid, SyntheticData]:
    """Resume the identical saved observations; never draw new noise on restart."""
    with h5py.File(path, 'r') as handle:
        grid = Grid(**{k: handle['grid/' + k][:] for k in ('centers', 'origin', 'upper', 'spacing', 'depth')},
                    audit=json.loads(handle.attrs['grid_audit']))
        noise, observations = {}, {}
        for key in handle:
            if key.startswith('noise_'):
                level = int(key.split('_')[1])
                observations[level] = handle[key + '/observed_arrivals_s'][:]
                noise[level] = handle[key + '/added_noise_s'][:]
        data = SyntheticData(handle['truth/hypotheses'][:], handle['truth/exact_arrivals_s'][:],
                             handle['initial_hypotheses'][:], handle['stations/coordinates_km'][:], observations, noise)
    return grid, data
