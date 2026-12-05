"""Cell centers and physical depths; actual axes X east/Y north/Z up."""
from __future__ import annotations
import logging
from pathlib import Path
import h5py
import numpy as np
import yaml
from eikonal_inversion.data import Grid, document


def read_geometry(path: Path) -> tuple[dict, list[tuple[str, dict]], dict]:
    """Merge identical archived voxel records, never choose between conflicts.

    The inspected document store can contain several dataset/generation copies
    of the same physical cell. Neither their record IDs nor their count defines
    the inversion shape. All copies must agree on cell coordinates.
    """
    voxels={};first_record={};duplicates=0
    with h5py.File(path,'r') as handle:
        records=handle['collections/voxel_info/records']
        for name,record in records.items():
            value=document(record)['data']['value']
            index=tuple(int(v) for v in value['voxel'].split(','))
            xyz=np.asarray(value['coords'],dtype=float)
            if len(index)!=3 or min(index)<0 or xyz.shape!=(3,) or not np.isfinite(xyz).all():
                raise ValueError(f'Invalid voxel index/coordinates in record {name}: {index}')
            if index in voxels:
                if not np.array_equal(voxels[index],xyz):
                    raise ValueError(f'Conflicting voxel coordinates at {index}: '
                                     f'{first_record[index]} and {name}; no generation was selected silently.')
                duplicates+=1
            else:
                voxels[index]=xyz;first_record[index]=name
        metrics=handle['collections/voxel_info/metrics']
        headers=[(name,document(record).get('header',{})) for name,record in metrics.items()]
        audit=dict(stored_records=len(records),unique_voxels=len(voxels),identical_duplicate_records=duplicates)
    logging.getLogger(__name__).info('Voxel geometry: %d stored records, %d unique cells, %d identical copies merged',
                                    audit['stored_records'],audit['unique_voxels'],duplicates)
    return voxels,headers,audit


def load_model(folder: Path, config: dict) -> Grid:
    """Validate complete unique geometry, then apply velocity-derived S bounds.

    Reads the archive without editing it. The original inversion's stricter
    record reader is left unchanged; physical depth and reference semantics are
    identical to that reader.
    """
    folder=Path(folder)
    preprocessing=yaml.safe_load((folder/'config.yaml').read_text(encoding='utf-8'))
    voxels,headers,_=read_geometry(folder/'voxel_info.hd5')
    if not voxels:raise ValueError('voxel_info.hd5 contains no voxel records.')
    shape=tuple(int(v) for v in np.max(list(voxels),axis=0)+1)
    if len(voxels)!=int(np.prod(shape)):
        raise ValueError(f'Unique voxel indices do not form a complete rectangular 3-D grid: '
                         f'{len(voxels)} cells for shape {shape} (expected {np.prod(shape)}).')
    for name,header in headers:
        if 'number_of_voxels' in header and int(header['number_of_voxels'])!=len(voxels):
            raise ValueError(f'Voxel metadata count conflicts with unique geometry: {name}')
        if 'grid_shape' in header:
            declared=header['grid_shape']
            if not isinstance(declared,dict) or not all(k in declared for k in ('n','m','l')):
                raise ValueError(f'Invalid saved grid_shape metadata: {name}')
            if tuple(declared[k] for k in ('n','m','l'))!=shape:
                raise ValueError(f'Voxel metadata grid_shape conflicts with unique geometry: {name}')
    centers=np.full((*shape,3),np.nan)
    for index,xyz in voxels.items():centers[index]=xyz
    corners=preprocessing['STUDY_AREA']['corners']
    points=np.asarray([value['local'] for value in corners.values()],dtype=float)
    origin=points.min(axis=0);spacing=(points.max(axis=0)-origin)/shape
    if not np.isfinite(spacing).all() or (spacing<=0).any():raise ValueError('Invalid voxel cell dimensions')
    expected=np.stack(np.meshgrid(*[origin[d]+(np.arange(shape[d])+.5)*spacing[d] for d in range(3)],indexing='ij'),axis=-1)
    if not np.allclose(centers,expected,rtol=0,atol=1e-6):
        raise ValueError('Stored voxel indices must correspond to X, Y, Z on a regular Cartesian grid.')
    z0,z1=corners['bottom_SW']['local'][2],corners['top_SW']['local'][2]
    d0,d1=corners['bottom_SW']['geo'][2],corners['top_SW']['geo'][2]
    if z1<=z0 or not np.isclose((d1-d0)/(z1-z0),-1):
        raise ValueError('Expected the saved Z-up / depth-down study-area transform.')
    depth=d0+(centers[...,2]-z0)*(d1-d0)/(z1-z0)
    model_name=config['reference_velocity_model']
    if model_name not in preprocessing:raise ValueError(f'Missing reference P velocity model: {model_name}')
    profile=preprocessing[model_name]
    edges=np.asarray(profile['depth_bin_edges_km'],dtype=float);velocity=np.asarray(profile['Vp'],dtype=float)
    if (len(edges)!=len(velocity)+1 or not np.isfinite(edges).all() or (np.diff(edges)<=0).any()
            or not np.isfinite(velocity).all() or (velocity<=0).any() or depth.min()<edges[0] or depth.max()>edges[-1]):
        raise ValueError('Reference P velocity model is invalid or does not cover voxel depths.')
    reference=1/velocity[np.minimum(np.searchsorted(edges[1:],depth,side='right'),len(velocity)-1)]
    low,high=config['velocity_bounds']
    if not 0<low<1<high:raise ValueError('velocity_bounds must straddle one')
    return Grid(centers,origin,spacing,depth,reference,reference/high,reference/low)
