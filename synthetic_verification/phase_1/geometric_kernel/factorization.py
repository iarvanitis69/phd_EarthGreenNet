"""Streaming Householder QR followed by exact SVD of each nested factor."""
import numpy as np
from scipy.linalg import get_lapack_funcs, qr, svd
from scipy.special import xlogy


class StreamingQR:
    def __init__(self, matrix, rows, cfg):
        self.columns = np.flatnonzero(sum(np.asarray(matrix[i:min(i+512, rows)].sum(axis=0)).ravel()
                                         for i in range(0, rows, 512)) > 0)
        self.matrix = matrix
        self.block = cfg["qr_block_rows"]
        self.end = 0
        self.r = np.empty((0, len(self.columns)))
        self.y = None

    def advance(self, end, targets):
        n = len(self.columns)
        for start in range(self.end, end, self.block):
            stop = min(start + self.block, end)
            incoming = self.matrix[start:stop]
            if n != self.matrix.shape[1]:
                incoming = incoming[:, self.columns]
            a = np.empty((len(self.r)+stop-start, n), order="F")
            a[:len(self.r)] = self.r
            a[len(self.r):] = incoming.toarray()
            old_y = self.y if self.y is not None else np.empty((0, targets.shape[1]))
            rhs = np.asfortranarray(np.vstack((old_y, targets[start:stop])))
            geqrf, ormqr = get_lapack_funcs(("geqrf", "ormqr"), (a,))
            work = int(geqrf(a, lwork=-1)[2][0])
            packed, tau, _, status = geqrf(a, lwork=work, overwrite_a=True)
            if status:
                raise ArithmeticError(f"GEQRF failed with status {status}")
            reflectors = np.asfortranarray(packed[:, :len(tau)])
            work = int(ormqr("L", "T", reflectors, tau, rhs, -1)[1][0])
            q_rhs, _, status = ormqr("L", "T", reflectors, tau, rhs, work, overwrite_c=True)
            if status:
                raise ArithmeticError(f"ORMQR failed with status {status}")
            k = min(a.shape)
            self.r = np.triu(packed[:k])
            self.y = q_rhs[:k].copy()
        self.end = end
        return svd(self.r, full_matrices=False, check_finite=False)


def spectrum(s, rows, cols):
    rank = int(np.count_nonzero(s > s[0] * np.finfo(float).eps * max(rows, cols)))
    p = s / s.sum()
    return dict(numerical_rank=rank, effective_rank=float(np.exp(-xlogy(p, p).sum())),
                null_dimension=cols-rank, condition_number=float(s[0]/s[rank-1]) if rank==cols else np.inf,
                resolved_condition_number=float(s[0]/s[rank-1]))


class ProjectedSVD:
    """Refit in a randomized training-row subspace without forming dense A."""

    def __init__(self, matrix, rows, cfg):
        self.matrix = matrix
        self.columns = np.arange(matrix.shape[1])
        self.cap = cfg["projected_svd_rank"]
        rng = np.random.default_rng(cfg["seed"])
        self.buckets = rng.integers(self.cap, size=rows)
        self.signs = rng.choice((-1., 1.), size=rows)
        self.sketch = np.zeros((self.cap, matrix.shape[1]))
        self.end = 0
        self.energy = 0.
        self.exact = StreamingQR(matrix, rows, cfg)
        self.exact.columns = self.columns
        self.exact.r = np.empty((0, len(self.columns)))

    def advance(self, end, targets):
        for i in range(self.end, end):
            start, stop = self.matrix.indptr[i:i+2]
            data = self.matrix.data[start:stop]
            indices = self.matrix.indices[start:stop]
            self.sketch[self.buckets[i], indices] += self.signs[i] * data
            self.energy += data @ data
        self.end = end
        self.projected = end > self.cap
        if not self.projected:
            self.y = None
            left, singular, right = self.exact.advance(end, targets)
            self.y = self.exact.y
            self.captured_energy = 1.
            return left, singular, right

        # Orthogonalize the sketch, then solve against all actual training rows.
        basis, _ = qr(self.sketch.T, mode="economic", check_finite=False)
        reduced = np.empty((end, self.cap), order="F")
        for first in range(0, end, 512):
            stop = min(first+512, end)
            reduced[first:stop] = self.matrix[first:stop].toarray() @ basis
        projected_energy = np.linalg.norm(reduced, "fro")**2
        self.captured_energy = min(1., projected_energy / self.energy)
        left, singular, right = svd(reduced, full_matrices=False, check_finite=False, overwrite_a=True)
        self.y = targets[:end]
        return left, singular, right @ basis.T
