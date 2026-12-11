"""Reciprocal Eikonal forward calculation with a homogeneous exterior."""
import ctypes as ct
from itertools import product
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np


class Eikonal:
    def __init__(self, grid, sources, receivers, config, subdivisions):
        self.grid = grid
        self.reference = 1 / config["reference_velocity_km_s"]
        self.subdivisions = subdivisions
        self.spacing = grid.spacing / subdivisions
        padding = config["eikonal_padding_voxels"]
        low_cell = np.floor((np.minimum(receivers.min(0), grid.origin) - grid.origin) / grid.spacing).astype(int)
        upper = grid.origin + grid.spacing * grid.shape
        high_cell = np.ceil((np.maximum(receivers.max(0), upper) - grid.origin) / grid.spacing).astype(int)
        low_cell -= padding
        high_cell += padding
        self.origin = grid.origin + low_cell * grid.spacing
        self.shape = tuple(map(int, (high_cell - low_cell) * subdivisions + 1))
        if np.prod(self.shape) > config["eikonal_max_nodes"]:
            raise ValueError(f"Eikonal grid {self.shape} exceeds configured node budget")
        self.interior = tuple(slice(a, a+b) for a, b in
                              zip(-low_cell * subdivisions, np.asarray(grid.shape) * subdivisions))
        self.inv_h2 = np.ascontiguousarray(self.spacing ** -2)
        receiver_sites, inverse = np.unique(receivers, axis=0, return_inverse=True)
        self.groups = [(point, np.flatnonzero(inverse == i)) for i, point in enumerate(receiver_sites)]
        self.source_stencils = self.stencil(sources)
        self.distances = np.linalg.norm(sources - receivers, axis=1)
        self.scratch = TemporaryDirectory(prefix="phase1-fmm-")
        library = Path(self.scratch.name) / "fmm.so"
        kernel = Path(__file__).resolve().parents[2] / "synthetic_fmm_reference.cpp"
        subprocess.run(["g++", "-std=c++17", "-O3", "-ffp-contract=off", "-shared", "-fPIC",
                        str(kernel), "-o", str(library)], check=True)
        self.library = ct.CDLL(str(library))
        self.march = self.library.godunov_fmm
        doubles = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
        integers = np.ctypeslib.ndpointer(dtype=np.int64, flags="C_CONTIGUOUS")
        self.march.argtypes = [ct.c_int64] * 3 + [doubles, doubles, ct.c_int64, integers,
                                                doubles, doubles, integers]
        self.march.restype = ct.c_int
        self.homogeneous_samples = None

    def stencil(self, points):
        fractional = (points - self.origin) / self.spacing
        base = np.floor(fractional).astype(int)
        bits = np.array(list(product((0, 1), repeat=3)))
        nodes = base[:, None, :] + bits
        indices = np.ravel_multi_index(np.moveaxis(nodes, 2, 0), self.shape)
        weight = fractional[:, None, :] - base[:, None, :]
        return indices.astype(np.int64), np.prod(np.where(bits, weight, 1 - weight), axis=2)

    def simulate(self, cells, mask):
        analytic = self.reference * self.distances[mask]
        if np.all(cells == self.reference):
            return analytic
        if self.homogeneous_samples is None:
            self.homogeneous_samples = self.raw(np.full(self.grid.shape, self.reference), np.ones(len(mask), bool))
        return analytic + self.raw(cells, mask) - self.homogeneous_samples[mask]

    def raw(self, cells, mask):
        if not np.isfinite(cells).all() or np.any(cells <= 0):
            raise ValueError("Eikonal requires finite positive slowness")
        fine = np.full(np.asarray(self.shape) - 1, self.reference)
        refined = cells
        for axis in range(3):
            refined = np.repeat(refined, self.subdivisions, axis=axis)
        fine[self.interior] = refined
        padded = np.pad(fine, 1, mode="edge")
        nx, ny, nz = self.shape
        nodes = sum(padded[i:i+nx, j:j+ny, k:k+nz] for i, j, k in product((0, 1), repeat=3)) / 8
        nodes = nodes.ravel()
        times = np.empty(nodes.size)
        parents = np.empty((nodes.size, 3), dtype=np.int64)
        output = np.empty(len(mask))
        receivers, weights = self.source_stencils
        for station, group in self.groups:
            group = group[mask[group]]
            if not len(group):
                continue
            seed_ids, seed_weights = self.stencil(station[None, :])
            seed_ids, seed_weights = seed_ids[0], seed_weights[0]
            seed_xyz = self.origin + np.array(np.unravel_index(seed_ids, self.shape)).T * self.spacing
            distance = np.linalg.norm(seed_xyz - station, axis=1)
            seed_slowness = nodes[seed_ids]
            seed_times = distance * (seed_slowness + seed_slowness @ seed_weights) / 2
            if self.march(*self.shape, self.inv_h2, nodes, len(seed_ids), seed_ids, seed_times, times, parents):
                raise RuntimeError(f"Fast marching failed at station {station.tolist()}")
            output[group] = np.sum(times[receivers[group]] * weights[group], axis=1)
        return output[mask]
