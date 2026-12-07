"""Exact cell lengths for a segment clipped to the rectangular grid."""
import numpy as np


def voxel_lengths(source, station, grid):
    source, station = np.asarray(source), np.asarray(station)
    direction = station - source
    distance = np.linalg.norm(direction)
    empty = (np.empty(0, dtype=int), np.empty(0))
    if distance == 0:
        return empty
    start, stop = 0., 1.
    crossings = []
    for axis, count in enumerate(grid.shape):
        planes = grid.origin[axis] + grid.spacing[axis] * np.arange(count + 1)
        if direction[axis] == 0:
            if not planes[0] <= source[axis] <= planes[-1]:
                return empty
            continue
        times = (planes - source[axis]) / direction[axis]
        start, stop = max(start, min(times[0], times[-1])), min(stop, max(times[0], times[-1]))
        crossings.extend(times[1:-1])
    if stop <= start:
        return empty
    cuts = np.unique([start, *(t for t in crossings if start < t < stop), stop])
    cuts = cuts[np.r_[True, np.diff(cuts) > 16 * np.finfo(float).eps]]
    if len(cuts) < 2:
        return empty
    cuts[-1] = stop
    midpoints = source + ((cuts[:-1] + cuts[1:]) / 2)[:, None] * direction
    cells = np.floor((midpoints - grid.origin) / grid.spacing).astype(int)
    cells = np.clip(cells, 0, np.asarray(grid.shape) - 1)
    lengths = np.diff(cuts) * distance
    np.testing.assert_allclose(lengths.sum(), (stop - start) * distance, rtol=1e-12)
    return np.ravel_multi_index(cells.T, grid.shape), lengths
