"""Small anisotropic off-grid fixtures, independent of preprocessing archives."""
from __future__ import annotations

import numpy as np
from incremental_eikonal_inversion.settings import load_config
from incremental_eikonal_inversion.data import Grid, Event, Hypothesis


def problem(shape=(6, 6, 4)):
    config = load_config()
    config['voxel_averaging']['mode']='arithmetic'  # historical invariant fixtures
    config['spatial_smoothing']['enabled']=False
    config['search']['ray_a_bounds']=[-10.,10.]
    config['solver']['invalidation_fallback_fraction'] = 1.
    config['search'].update(trials=12, minimum_trials=1, no_improvement_patience=8,
                            startup_trials=4, target_mse_s2=1e-10)
    config['processing']['max_geometry_passes'] = 10
    spacing = np.array([.6, .7, .5])
    centers = np.stack(np.meshgrid(*[(np.arange(n)+.5)*d for n, d in zip(shape, spacing)], indexing='ij'), axis=-1)
    reference = np.full(shape, .2)
    grid = Grid(centers, np.zeros(3), spacing, shape[2]*spacing[2]-centers[..., 2],
                reference, reference*.8, reference*1.2)
    source = np.array([.23, .36, .31])
    receivers = np.array([[shape[0]*spacing[0]-.2, shape[1]*spacing[1]-.3, .7],
                          [shape[0]*spacing[0]-.4, .45, shape[2]*spacing[2]-.2]])
    event = Event('synthetic_0', ('S1', 'S2'), receivers, np.zeros(2), np.ones(2),
                  Hypothesis(source, 0.), '2025-01-01T00:00:00+00:00', {'source': 'synthetic'})
    return config, grid, event
