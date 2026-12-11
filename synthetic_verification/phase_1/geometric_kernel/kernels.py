"""Partition-of-unity Gaussian integration and disk-backed CSR storage."""
from contextlib import ExitStack
from pathlib import Path

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy import sparse
from scipy.special import softmax


def clipped_segments(source, receiver, grid):
    direction = receiver - source
    distance = np.linalg.norm(direction, axis=1)
    if np.any(distance <= 0):
        raise ValueError("Coincident event and receiver")
    # Selected sources are inside the rectangular model.
    end = grid.origin + grid.spacing * grid.shape
    if np.any(source < grid.origin) or np.any(source > end):
        raise ValueError("Every source must lie inside the grid")
    with np.errstate(divide="ignore", invalid="ignore"):
        exit_time = np.where(direction == 0, np.inf,
                             (np.where(direction > 0, end, grid.origin) - source) / direction)
    fraction = np.minimum(1, np.maximum(0, exit_time.min(axis=1)))
    return direction * fraction[:, None], distance * fraction, distance


def basis_axis(coords, count, sigma):
    centers = np.arange(count) + 0.5
    return softmax(-0.5 * ((coords[..., None] - centers) / sigma)**2, axis=-1)


def integrate(source, delta, length, grid, sigma, panel, order):
    """Yield dense row batches. Axis-wise normalization is exact by separability."""
    start = (source - grid.origin) / grid.spacing
    step = delta / grid.spacing
    panels = np.maximum(1, np.ceil(np.linalg.norm(step, axis=1) / panel).astype(int))
    nodes, gauss_weights = leggauss(order)
    nx, ny, nz = grid.shape
    for first in range(0, len(source), 48):
        sl = slice(first, first + 48)
        counts = panels[sl]
        interval = np.arange(counts.max())
        parameter = (interval[None, :, None] + (nodes + 1)/2) / counts[:, None, None]
        weights = (interval[None, :, None] < counts[:, None, None]) * (gauss_weights/2)
        weights = weights.reshape(len(counts), -1) * (length[sl] / counts)[:, None]
        coords = start[sl, None, :] + parameter.reshape(len(counts), -1, 1) * step[sl, None, :]
        gx, gy, gz = (basis_axis(coords[..., a], n, sigma) for a, n in enumerate(grid.shape))
        # Suppress subnormal arithmetic in the BLAS contraction. The omitted
        # probability at any point is at most sum(grid.shape) * 1e-16.
        for axis_weights in (gx, gy, gz):
            axis_weights[axis_weights < 1e-16] = 0.
        transverse = (gy[..., None] * gz[..., None, :]).reshape(len(counts), -1, ny*nz)
        values = (gx.transpose(0, 2, 1) @ (weights[..., None] * transverse)).reshape(-1, nx*ny*nz)
        yield sl, values


def sparsify(values, length, fraction):
    kept = np.where(values > fraction * length[:, None], values, 0.)
    surviving = kept.sum(axis=1)
    if np.any((length > 0) & (surviving == 0)):
        raise ArithmeticError("Gaussian threshold removed an entire ray")
    scale = np.divide(length, surviving, out=np.ones_like(length), where=surviving > 0)
    return kept * scale[:, None]


def write_kernel(path, source, delta, length, grid, sigma, cfg):
    path.mkdir()
    offsets = [0]
    max_before = max_after = max_dropped = 0.
    with ExitStack() as stack:
        data = stack.enter_context((path / "weights.f64").open("wb"))
        indices = stack.enter_context((path / "columns.i32").open("wb"))
        for sl, dense in integrate(source, delta, length, grid, sigma,
                                   cfg["quadrature_panel_voxels"], cfg["quadrature_order"]):
            if np.any(dense < 0):
                raise ArithmeticError("Negative Gaussian weight")
            max_before = max(max_before, np.max(np.abs(dense.sum(axis=1) - length[sl])))
            kept = sparsify(dense, length[sl], cfg["drop_row_fraction"])
            max_after = max(max_after, np.max(np.abs(kept.sum(axis=1) - length[sl])))
            max_dropped = max(max_dropped, np.max(np.abs(kept - dense).sum(axis=1)))
            matrix = sparse.csr_matrix(kept)
            matrix.data.astype("<f8", copy=False).tofile(data)
            matrix.indices.astype("<i4", copy=False).tofile(indices)
            offsets.extend((offsets[-1] + matrix.indptr[1:].astype(np.int64)).tolist())
    if max(max_before, max_after) > 1e-9:
        raise ArithmeticError("Kernel row sum does not match inside ray length")
    if offsets[-1] >= 2**31:
        raise ValueError("Matrix exceeds CSR int32 storage")
    np.save(path / "indptr.npy", np.array(offsets, dtype=np.int32))
    np.save(path / "shape.npy", (len(length), np.prod(grid.shape)))
    return dict(max_raw_row_sum_error_km=max_before, max_saved_row_sum_error_km=max_after,
                max_pruning_l1_km=max_dropped, nnz=offsets[-1], weight_unit="km")


def load_kernel(path):
    path = Path(path)
    return sparse.csr_matrix((np.memmap(path/"weights.f64", mode="r", dtype="<f8"),
                              np.memmap(path/"columns.i32", mode="r", dtype="<i4"),
                              np.load(path/"indptr.npy")), shape=tuple(np.load(path/"shape.npy")), copy=False)
