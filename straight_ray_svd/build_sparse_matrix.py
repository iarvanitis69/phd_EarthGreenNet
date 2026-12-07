"""Construct CSR ray lengths and whiten independent within-event contrasts."""
from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.linalg import helmert

from .straight_ray_tracing import voxel_lengths


@dataclass
class Event:
    name: str
    source: np.ndarray
    station_ids: list
    stations: np.ndarray
    times: np.ndarray


def assemble(events, grid):
    rays = []
    transforms = []
    for event in events:
        indices, data, indptr = [], [], [0]
        for station in event.stations:
            cells, lengths = voxel_lengths(event.source, station, grid)
            indices.extend(cells)
            data.extend(lengths)
            indptr.append(len(indices))
        block = sparse.csr_matrix((data, indices, indptr), shape=(len(event.stations), np.prod(grid.shape)))
        rays.append(block)
        transforms.append(sparse.csr_matrix(helmert(len(event.stations))))
    lengths = sparse.vstack(rays, format='csr')
    contrasts = sparse.block_diag(transforms, format='csr')
    times = np.concatenate([event.times for event in events])
    return lengths, (contrasts @ lengths).tocsr(), contrasts @ times


def coverage(lengths, events):
    event_count = np.zeros(lengths.shape[1], dtype=int)
    start = 0
    for event in events:
        stop = start + len(event.stations)
        event_count[np.unique(lengths[start:stop].indices)] += 1
        start = stop
    return dict(event_count=event_count, ray_count=lengths.getnnz(axis=0),
                total_length_km=np.asarray(lengths.sum(axis=0)).ravel())
