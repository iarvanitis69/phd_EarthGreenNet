"""Read the actual voxel geometry without importing older inversion packages."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import yaml


def sha256(path: Path) -> str:
    """Hash an input without altering it."""
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def unwrap(value: Any) -> Any:
    """Decode the inspected Mongo numeric wrappers in voxel_info.hd5."""
    if isinstance(value, dict):
        if len(value) == 1:
            for name in ('$numberDouble', '$numberInt', '$numberLong', '$numberDecimal'):
                if name in value:
                    return float(value[name]) if name in ('$numberDouble', '$numberDecimal') else int(value[name])
        return {key: unwrap(item) for key, item in value.items()}
    if isinstance(value, list):
        return [unwrap(item) for item in value]
    return value


def document(dataset: h5py.Dataset) -> dict:
    """Read one scalar/string-array JSON document from the real HDF5 schema."""
    value = dataset.asstr()[()]
    return unwrap(json.loads(value if isinstance(value, str) else '\n'.join(value.ravel())))


@dataclass(frozen=True)
class Grid:
    centers: np.ndarray
    origin: np.ndarray
    upper: np.ndarray
    spacing: np.ndarray
    depth: np.ndarray
    audit: dict

    @property
    def shape(self) -> tuple[int, int, int]:
        return self.depth.shape


def load_grid(folder: Path) -> Grid:
    """Preserve I/J/K, centers, dimensions and the preprocessing depth transform."""
    config = yaml.safe_load((folder / 'config.yaml').read_text())
    voxels: dict[tuple[int, int, int], np.ndarray] = {}
    duplicates = 0
    with h5py.File(folder / 'voxel_info.hd5', 'r') as handle:
        group = handle['collections/voxel_info']
        for record in group['records'].values():
            value = document(record)['data']['value']
            index = tuple(int(v) for v in value['voxel'].split(','))
            xyz = np.asarray(value['coords'], dtype=float)
            if len(index) != 3 or min(index) < 0 or xyz.shape != (3,) or not np.isfinite(xyz).all():
                raise ValueError(f'Invalid voxel record: {index}')
            if index in voxels:
                if not np.array_equal(voxels[index], xyz):
                    raise ValueError(f'Conflicting voxel generations at {index}; cannot choose silently')
                duplicates += 1
            voxels[index] = xyz
        headers = [document(d).get('header', {}) for d in group['metrics'].values()]
    if not voxels:
        raise ValueError('No voxel records')
    shape = tuple((np.max(list(voxels), axis=0) + 1).tolist())
    if len(voxels) != np.prod(shape):
        raise ValueError('Voxel indices do not form a complete rectangular grid')
    for header in headers:
        if 'number_of_voxels' in header and int(header['number_of_voxels']) != len(voxels):
            raise ValueError('Voxel metadata conflicts with physical geometry')
    corners = config['STUDY_AREA']['corners']
    points = np.asarray([c['local'] for c in corners.values()])
    origin, upper = points.min(0), points.max(0)
    spacing = (upper - origin) / shape
    if (spacing <= 0).any():
        raise ValueError('Invalid grid dimensions')
    centers = np.empty((*shape, 3))
    for index, xyz in voxels.items():
        centers[index] = xyz
    expected = np.stack(np.meshgrid(*[origin[d] + (np.arange(shape[d]) + .5) * spacing[d]
                                     for d in range(3)], indexing='ij'), axis=-1)
    if not np.allclose(centers, expected, rtol=0, atol=1e-6):
        raise ValueError('Indices and Cartesian voxel centers disagree')
    bottom, top = corners['bottom_SW'], corners['top_SW']
    ratio = (top['geo'][2] - bottom['geo'][2]) / (top['local'][2] - bottom['local'][2])
    if not np.isclose(ratio, -1):
        raise ValueError('Expected Z up and physical depth down')
    depth = bottom['geo'][2] + (centers[..., 2] - bottom['local'][2]) * ratio
    audit = dict(preprocessing=str(folder), voxel_file=str(folder / 'voxel_info.hd5'),
                 voxel_sha256=sha256(folder / 'voxel_info.hd5'),
                 configuration_sha256=sha256(folder / 'config.yaml'), shape=list(shape),
                 spacing_km=spacing.tolist(), origin_km=origin.tolist(), upper_km=upper.tolist(),
                 identical_duplicates=duplicates, voxel_count=len(voxels),
                 axes='I=X east, J=Y north, K=Z up; physical depth positive down',
                 field_parameterization='one common scalar slowness; no independent voxel parameters')
    return Grid(centers, origin, upper, spacing, depth, audit)


@dataclass(frozen=True)
class Region:
    center: np.ndarray
    radius: float
    lower: np.ndarray
    upper: np.ndarray
    time_lower: float
    time_upper: float

    def contains(self, hypothesis: np.ndarray, atol: float = 1e-9) -> bool:
        return bool(np.linalg.norm(hypothesis[:3] - self.center) <= self.radius + atol
                    and (hypothesis[:3] >= self.lower - atol).all()
                    and (hypothesis[:3] <= self.upper + atol).all()
                    and self.time_lower - atol <= hypothesis[3] <= self.time_upper + atol)


def build_region(grid: Grid, initial: np.ndarray, stations: np.ndarray,
                 observed: np.ndarray, config: dict) -> Region:
    """Exact previous 30%-nearest/20%-earliest rules, including depth clipping."""
    center = initial[:3].copy()
    radius = config['search']['spatial_fraction'] * float(np.linalg.norm(stations - center, axis=1).min())
    dt = config['search']['time_fraction'] * abs(float(observed.min()) - initial[3])
    lower, upper = grid.origin.copy(), grid.upper.copy()
    bottom = float(grid.depth.flat[0] + grid.centers[..., 2].flat[0])
    lower[2] = max(lower[2], bottom - config['depth_limits_km'][1])
    upper[2] = min(upper[2], bottom - config['depth_limits_km'][0])
    if radius <= 0 or dt <= 0 or (center < lower).any() or (center > upper).any():
        raise ValueError('Invalid initial hypothesis or zero search interval')
    return Region(center, radius, lower, upper, float(initial[3] - dt), float(initial[3] + dt))
