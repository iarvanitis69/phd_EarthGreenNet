"""Economy SVD and a separate box-constrained least-squares comparison."""
import numpy as np
from scipy import linalg, sparse
from scipy.optimize import lsq_linear


class Inversion:
    def __init__(self, matrix, reference, max_dense_mib):
        # Untraversed columns are exactly zero and need no factorization.
        self.active = np.unique(matrix.indices)
        a = matrix[:, self.active]
        self.matrix, self.reference = matrix, reference
        m, n = a.shape
        self.dense_mib = 8 * (3*m*n + (m+n)*min(m,n) + 4*min(m,n)**2) / 2**20
        if self.dense_mib > max_dense_mib:
            raise MemoryError(f'Estimated SVD workspace {self.dense_mib:.1f} MiB exceeds budget')
        self.u, self.s, self.vt = linalg.svd(a.toarray(), full_matrices=False)
        self.numerical = self.s > max(m, n) * np.finfo(float).eps * (self.s[0] if self.s.size else 0)

    def estimate(self, observations, cutoff, damping, sigma):
        s = self.s
        keep = self.numerical & (s >= cutoff * s[0]) if s.size else self.numerical
        gain = np.zeros_like(s)
        gain[keep] = s[keep] / (s[keep]**2 + damping**2)
        reference = self.reference
        residual = observations - (self.matrix @ reference)[:, None]
        model = np.broadcast_to(reference[:, None], (len(reference), observations.shape[1])).copy()
        vectors = self.vt.T
        model[self.active] += vectors @ (gain[:, None] * (self.u.T @ residual))
        resolution = np.zeros_like(reference)
        null = np.ones_like(reference)
        noise = np.zeros_like(reference)
        resolution[self.active] = vectors**2 @ (gain * s)
        null[self.active] -= np.sum(vectors[:, keep]**2, axis=1)
        noise[self.active] = np.sqrt(vectors**2 @ gain**2)
        return dict(model=model, delta=model-reference[:, None], resolution_diagonal=resolution,
                    null_space_diagonal=null, timing_std=noise[:, None] * np.asarray(sigma),
                    effective_rank=int(keep.sum()), numerical_rank=int(self.numerical.sum()),
                    nullity=len(reference)-int(keep.sum()),
                    numerical_nullity=len(reference)-int(self.numerical.sum()),
                    condition=float(s[keep][0]/s[keep][-1]) if keep.any() else np.inf,
                    outside_bounds=np.sum(abs(model-reference[:, None]) > .2*reference[:, None], axis=0))

    def bounded(self, observations, damping):
        model = np.broadcast_to(self.reference[:, None], (len(self.reference), observations.shape[1])).copy()
        if not len(self.active):
            return model
        matrix = self.matrix[:, self.active]
        rhs = observations - (self.matrix @ self.reference)[:, None]
        if damping:
            matrix = sparse.vstack([matrix, damping*sparse.eye(len(self.active))], format='csr')
            rhs = np.vstack([rhs, np.zeros((len(self.active), rhs.shape[1]))])
        limit = .2*self.reference[self.active]
        for column, target in enumerate(rhs.T):
            result = lsq_linear(matrix, target, bounds=(-limit, limit), tol=1e-10)
            if not result.success:
                raise RuntimeError(f'Bounded least squares failed: {result.message}')
            model[self.active, column] += result.x
        return model
