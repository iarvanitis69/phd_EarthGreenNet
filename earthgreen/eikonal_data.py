"""Ray-free HDF5 input for a full rectangular Eikonal model.

Prefer embedded XYZ fields. For older compact archives, use only cart coordinates
from the explicitly recorded companion boundaries.hd5; never read Lk or ray voxels.
"""
from dataclasses import dataclass
import json
from pathlib import Path

import h5py
import numpy as np
import yaml

from .compact import compact_splits


@dataclass
class Spectrum:
    event: str
    station: str
    frequencies: np.ndarray
    phase: np.ndarray
    mask: np.ndarray
    reference_ns: object
    component: str
    pair_frequency_records: dict
    pair_token: str


@dataclass
class Geometry:
    shape: tuple
    origin: np.ndarray
    spacing: np.ndarray
    sources: dict
    stations: dict
    files: tuple = ()

    def validate_point(self, point, label):
        point=np.asarray(point,dtype=float)
        high=self.origin+self.spacing*self.shape
        if point.shape!=(3,) or not np.isfinite(point).all() or (point<self.origin-1e-8).any() or (point>high+1e-8).any():
            raise ValueError(f'{label}: XYZ {point.tolist()} is outside Eikonal domain {self.origin.tolist()} .. {high.tolist()}; no silent clipping/extension')
        return point

    def grid(self):
        ijk=np.indices(self.shape).reshape(3,-1).T
        ids=np.asarray([','.join(map(str,row)) for row in ijk])
        xyz=self.origin+(ijk+.5)*self.spacing
        edges=[]
        for row in ijk:
            index=np.ravel_multi_index(tuple(row),self.shape)
            for axis in range(3):
                for step in (-1,1):
                    neighbor=row.copy();neighbor[axis]+=step
                    if 0<=neighbor[axis]<self.shape[axis]:edges.append((index,np.ravel_multi_index(tuple(neighbor),self.shape)))
        return ids,xyz,np.asarray(edges,dtype=np.int64).reshape(-1,2)


def configured_grid(config_path):
    value=yaml.safe_load(Path(config_path).read_text());k=value['k']
    if type(k) is not int or k<1:raise ValueError('Grid k must be a positive integer')
    def local(value):
        return [value.get(axis+'_km',value.get(axis)) for axis in ('x','y','z')] if isinstance(value,dict) else value
    coords=np.asarray([local(row['local']) for row in value['STUDY_AREA']['corners'].values()],dtype=float)
    low,high=coords.min(0),coords.max(0)
    if not np.isfinite(coords).all() or (high<=low).any():raise ValueError('Invalid study-area bounds')
    shape=(4*k,4*k,k)
    return Geometry(shape,low,(high-low)/shape,{}, {})


def geometry_archive(input_file, settings):
    value=settings.get('eikonal',{}).get('geometry_archive','boundaries.hd5')
    return (Path(input_file).parent/value).resolve() if value else None


def _json(dataset):
    lines=dataset.asstr()[()]
    return json.loads(lines if isinstance(lines,str) else '\n'.join(lines.tolist()))


def _number(value):
    if isinstance(value,dict) and len(value)==1:
        return float(next(iter(value.values())))
    return float(value)


def _cart(archive,event,station=None):
    base=f'collections/boundaries/events/included/{event}'
    name='event.json' if station is None else station+'.json'
    if base+'/'+name not in archive:raise ValueError(f'Missing Eikonal XYZ metadata: {base}/{name}')
    record=_json(archive[base+'/'+name])
    point=record.get('data',record).get('included',{}).get('cart')
    if point is None:raise ValueError(f'Missing cart coordinates: {event}/{station or "source"}')
    return np.asarray([_number(v) for v in point])


def load_eikonal(input_file, event_ids, config_path, settings):
    """Read selected spectra and fixed Cartesian geometry, preserving published pairs."""
    geometry=configured_grid(config_path)
    observations=[];companion=None
    try:
        with h5py.File(input_file,'r') as archive:
            if archive.attrs.get('format')!='earthgreen_phase_only_inputs_v1':raise ValueError('Eikonal requires tensor_data phase-only HDF5')
            splits=compact_splits(archive)
            names=sorted(set(event_ids))
            if set(names)-set(archive['events']):raise ValueError('Unknown Eikonal event IDs')
            if 'grid' in archive:
                group=archive['grid']
                for key,expected in (('shape',geometry.shape),('origin_xyz_km',geometry.origin),('spacing_km',geometry.spacing)):
                    if key not in group or not np.allclose(group[key][:],expected,rtol=0,atol=1e-9):raise ValueError('Embedded Eikonal grid conflicts with preprocessing configuration')
            def legacy():
                nonlocal companion
                if companion is None:
                    path=geometry_archive(input_file,settings)
                    if path is None or not path.is_file():raise ValueError('Eikonal requires source_xyz_km and station_xyz_km in tensor_data or a configured geometry_archive with cart coordinates')
                    companion=h5py.File(path,'r');geometry.files=(str(path),)
                return companion
            for name in names:
                event=archive['events'][name]
                source=event['source_xyz_km'][:] if 'source_xyz_km' in event else _cart(legacy(),name)
                geometry.sources[name]=geometry.validate_point(source,name+'/source')
                seen=set()
                for label,pair in event['station_pairs'].items():
                    stations=label.split('__');key=tuple(sorted(stations))
                    if len(stations)!=2 or stations[0]==stations[1] or key in seen:raise ValueError('Invalid Eikonal station pair')
                    seen.add(key)
                    f=pair['common_accepted_freqs_of_pair'][:].astype(float)
                    if f.ndim!=1 or not len(f) or not np.isfinite(f).all() or (f<=0).any() or (np.diff(f)<=0).any():raise ValueError('Invalid accepted frequencies')
                    record={key:dict(freqs=f,source=pair.name,reference_ns=None)}
                    for station,field in zip(stations,('D_phase1','D_phase2')):
                        if (name,station) not in geometry.stations:
                            point=event[station]['station_xyz_km'][:] if station in event and 'station_xyz_km' in event[station] else _cart(legacy(),name,station)
                            geometry.stations[(name,station)]=geometry.validate_point(point,name+'/'+station)
                        phase=pair[field][:]
                        if phase.shape!=f.shape or not np.isfinite(phase).all() or not np.allclose(abs(phase),1):raise ValueError('Invalid phase-only spectra')
                        observations.append(Spectrum(name,station,f,phase.astype(np.complex128),np.ones(len(f),bool),None,'L',record,pair.name))
            if not observations:raise ValueError('No accepted Eikonal observations')
    finally:
        if companion is not None:companion.close()
    return observations,*geometry.grid(),geometry


def geometry_dependency(input_file,settings):
    """Fixed geometry is a versioned input, including geometry needed by Test."""
    with h5py.File(input_file,'r') as archive:
        for event in archive['events'].values():
            if 'source_xyz_km' not in event:return geometry_archive(input_file,settings)
            for label in event['station_pairs']:
                for name in label.split('__'):
                    if name not in event or 'station_xyz_km' not in event[name]:return geometry_archive(input_file,settings)
    return None
