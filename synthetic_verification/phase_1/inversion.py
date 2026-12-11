"""Stable truncated SVD with bounded dense storage and sparse ray operators."""
import numpy as np
from scipy.linalg import qr, svd
from scipy.special import xlogy


def model_fields(grid, config):
    rng = np.random.default_rng(config["seed"])
    xyz = np.indices(grid.shape).reshape(3, -1).T
    centers = grid.origin + (xyz + 0.5) * grid.spacing
    reference = 1 / config["reference_velocity_km_s"]
    for count in config["gaussian_counts"]:
        components = []
        delta = np.zeros(len(xyz))
        signs = np.resize([1., -1.], count)
        rng.shuffle(signs)
        for sign in signs:
            center = grid.origin + rng.uniform(0.1, 0.9, 3) * grid.spacing * grid.shape
            width = rng.uniform(1, 3, 3) * grid.spacing
            amplitude = sign * rng.uniform(0.5, 1)
            delta += amplitude * np.exp(-0.5 * np.sum(((centers - center) / width)**2, axis=1))
            components.append([*center, *width, amplitude])
        if count:
            scale = reference * config["max_relative_perturbation"] / np.max(np.abs(delta))
            delta *= scale
            for component in components:
                component[-1] *= scale
        yield count, reference + delta, components


class RaySVD:
    def __init__(self, matrix, max_active):
        self.active = np.flatnonzero(matrix.getnnz(axis=0))
        columns = len(self.active)
        self.voxels = matrix.shape[1]
        if not 0 < columns <= max_active:
            raise ValueError(f"Active columns {columns} outside configured SVD budget")
        self.matrix = matrix[:, self.active].tocsr()
        # QR reduction in row blocks preserves the singular spectrum without
        # squaring the condition number or materializing the full matrix.
        factor = np.empty((0, columns))
        for start in range(0, matrix.shape[0], columns):
            block = self.matrix[start:start + columns].toarray()
            factor = qr(np.vstack((factor, block)), mode="r", check_finite=False)[0][:columns]
        _, self.s, self.vt = svd(factor, full_matrices=False, check_finite=False)
        self.rank = int(np.count_nonzero(self.s > np.finfo(float).eps * max(matrix.shape) * self.s[0]))
        weights = self.s / self.s.sum()
        self.effective_rank = float(np.exp(-xlogy(weights, weights).sum()))

    def coefficients(self, rhs):
        vectors = self.vt[:self.rank]
        # u_j = A v_j / sigma_j. Use a second pass in blocks to avoid the
        # loss of accuracy from evaluating V.T @ (A.T @ rhs) / sigma**2.
        projection = np.zeros(self.rank)
        for start in range(0, self.rank, 32):
            end = min(start + 32, self.rank)
            left = (self.matrix @ vectors[start:end].T) / self.s[start:end]
            projection[start:end] = left.T @ rhs
        return projection / self.s[:self.rank]

    def reconstruct(self, coefficients, cutoff):
        rank = int(np.count_nonzero(self.s[:self.rank] >= cutoff * self.s[0]))
        vectors = self.vt[:rank]
        delta = np.zeros(self.voxels)
        resolution = np.zeros(self.voxels)
        delta[self.active] = coefficients[:rank] @ vectors
        resolution[self.active] = np.clip(np.einsum("ij,ij->j", vectors, vectors), 0, 1)
        return rank, delta, resolution
