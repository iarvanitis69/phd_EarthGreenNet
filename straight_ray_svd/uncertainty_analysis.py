"""Rebuild a joint inverse problem for each sampled set of hypocentres."""
from dataclasses import replace

import numpy as np

from .build_sparse_matrix import assemble
from .svd_inversion import Inversion


def monte_carlo(events, grid, reference, parameters, config, output):
    random = np.random.default_rng(config['seed'])
    low = np.asarray(grid.origin)
    high = low + grid.spacing * grid.shape
    base = np.asarray([event.source for event in events])
    if np.any((base < low) | (base > high)):
        raise ValueError('Monte Carlo requires recorded hypocentres inside the grid')
    direction = random.normal(size=(config['realizations'], len(events), 3))
    direction /= np.linalg.norm(direction, axis=2, keepdims=True)
    offsets = direction * random.random(size=direction.shape[:2])[..., None]**(1/3)
    for radius in config['radii_m']:
        group = output.create_group(f'{radius:g}_m')
        models = group.create_dataset('models', (config['realizations'], len(reference), len(parameters)),
                                      dtype='f8', chunks=(1, len(reference), len(parameters)), compression='gzip')
        sources = group.create_dataset('sources_km', (config['realizations'], len(events), 3), dtype='f8')
        covered = np.zeros(len(reference))
        for draw, offset in enumerate(offsets):
            points = base + offset * radius / 1000
            # Rejection sampling retains uniform volume inside the study domain.
            for index in np.flatnonzero(np.any((points < low) | (points > high), axis=1)):
                while True:
                    vector = random.normal(size=3)
                    point = base[index] + vector / np.linalg.norm(vector) * random.random()**(1/3) * radius / 1000
                    if np.all((point >= low) & (point <= high)):
                        points[index] = point
                        break
            sources[draw] = points
            moved = [replace(event, source=point) for event, point in zip(events, points)]
            if draw == 0 or radius:
                lengths, a, b = assemble(moved, grid)
                solver = Inversion(a, reference, config['max_dense_mib'])
                model = np.column_stack([
                    solver.estimate(b[:, i:i+1], *parameter, 0)['model'][:, 0]
                    for i, parameter in enumerate(parameters)
                ])
                hit = lengths.getnnz(axis=0) > 0
            models[draw] = model
            covered += hit
        group['ray_coverage_probability'] = covered / len(models)
        summaries = {key: np.empty(models.shape[1:]) for key in
                     ('mean', 'median', 'std', 'p025', 'p975', 'relative_uncertainty')}
        for start in range(0, len(reference), 256):
            section = slice(start, start+256)
            sample = models[:, section]
            mean, std = sample.mean(axis=0), sample.std(axis=0)
            lo, mid, hi = np.percentile(sample, [2.5, 50, 97.5], axis=0)
            for key, value in zip(summaries, (mean, mid, std, lo, hi, np.divide(std, abs(mean), out=np.full_like(std, np.nan), where=mean != 0))):
                summaries[key][section] = value
        for key, value in summaries.items():
            group[key] = value
