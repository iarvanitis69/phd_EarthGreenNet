"""One simultaneous six-face smoothing pass on the raw active-data snapshot.

No smoothed value is fed back as a data contribution or as a neighbor value.
Only actually observed neighbors vote. Never-observed cells cannot acquire a.
"""
from __future__ import annotations

from functools import lru_cache
import numpy as np

DEFAULTS=dict(enabled=False,**{'lambda':.5},neighborhood=6,observed_neighbors_only=True,
              update_previously_traversed_voxels=True,update_scheme='simultaneous')


def settings(config=None):
    result=dict(DEFAULTS)
    result.update((config or {}).get('spatial_smoothing',{}))
    return result


def validate(value,mode):
    if type(value['enabled']) is not bool:raise ValueError('spatial_smoothing.enabled must be boolean')
    if not np.isfinite(value['lambda']) or value['lambda']<0:raise ValueError('Smoothing lambda must be finite and nonnegative')
    if value['neighborhood']!=6 or value['observed_neighbors_only'] is not True or value['update_scheme']!='simultaneous':
        raise ValueError('Only six observed face-neighbors and a simultaneous raw-data snapshot are supported')
    if type(value['update_previously_traversed_voxels']) is not bool:raise ValueError('Invalid previously-traversed flag')
    if value['enabled'] and mode!='arithmetic':raise ValueError('Spatial smoothing requires arithmetic data means')


@lru_cache(maxsize=8)
def neighbor_table(shape):
    """Flat face-neighbor IDs; -1 denotes a boundary, with no wrap-around."""
    shape=tuple(shape);ids=np.arange(np.prod(shape)).reshape(shape)
    table=np.full((ids.size,6),-1,dtype=np.int64)
    for axis in range(3):
        lower=[slice(None)]*3;upper=list(lower)
        lower[axis]=slice(None,-1);upper[axis]=slice(1,None)
        a=ids[tuple(lower)].ravel();b=ids[tuple(upper)].ravel()
        table[a,2*axis+1]=b;table[b,2*axis]=a
    table.setflags(write=False)
    return table


def neighbors(data,counts,shape,cells=None):
    """Equal mean of finite in-domain neighbors with N>0, from one snapshot."""
    table=neighbor_table(tuple(shape))
    if cells is not None:table=table[np.asarray(cells,dtype=int)]
    valid=table>=0;safe=np.maximum(table,0)
    observed=valid&(np.asarray(counts).ravel()[safe]>0)
    values=np.asarray(data).ravel()[safe]
    number=observed.sum(axis=1)
    total=np.where(observed,values,0.).sum(axis=1)
    return np.divide(total,number,out=np.zeros(len(total)),where=number>0)


def combine(data,neighbor_mean,counts,ever,value):
    """Convex smoothing of a; return exactly the raw values for disabled/lambda=0."""
    data=np.asarray(data,dtype=float);counts=np.asarray(counts)
    if not value['enabled'] or value['lambda']==0:return data.copy()
    eligible=(counts>0)|(np.asarray(ever,dtype=bool)&value['update_previously_traversed_voxels'])
    lam=value['lambda'];out=np.zeros_like(data)
    out[eligible]=(counts[eligible]*data[eligible]+lam*np.asarray(neighbor_mean)[eligible])/(counts[eligible]+lam)
    return out


def snapshot(data,counts,ever,shape,value):
    data=np.asarray(data,dtype=float).reshape(shape)
    mean=(neighbors(data,counts,shape).reshape(shape) if value['enabled'] else np.zeros(shape))
    return mean,combine(data,mean,np.asarray(counts).reshape(shape),np.asarray(ever).reshape(shape),value)
