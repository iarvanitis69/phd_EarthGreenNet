"""Siddon path-length Jacobian."""
import numpy as np

from ..spatial_sensitivity_experiment.compute_kernels import ray_lengths


def ray_lengths_for_stations(source, stations, grid):
    return np.asarray([ray_lengths(np.stack((source,station)),grid) for station in stations])
