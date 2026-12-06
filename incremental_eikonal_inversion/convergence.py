"""Ray lengths, active voxel means and times together define numerical state."""
from __future__ import annotations

import numpy as np


def ray_signature(rays):
    memberships=tuple(tuple(sorted(ray.lengths)) for ray in rays)
    lengths=np.asarray([ray.lengths[cell] for ray,cells in zip(rays,memberships) for cell in cells])
    return memberships,lengths


def numeric_state(transaction,rays,times):
    active=set(transaction.base.voxel_rays)
    for cell,values in transaction.cells.items():
        if values:active.add(cell)
        else:active.discard(cell)
    smoothing=transaction.base.smoothing
    ever=()
    if smoothing['enabled'] and smoothing['lambda']>0:
        ever=tuple(sorted(set(np.flatnonzero(transaction.base.ever_traversed.ravel()))|transaction.traversed))
        active.update(ever)
    ids=np.asarray(sorted(active),dtype=int)
    memberships,lengths=ray_signature(rays)
    raw,neighbors,final,counts=transaction.overlay_components(ids)
    return dict(memberships=memberships,lengths=lengths,a_ids=tuple(ids.tolist()),
                a_values=final,a_data=raw,ever_ids=ever,times=np.asarray(times).copy())


def same_state(first,second,settings):
    """Membership equality alone is never evidence of a weighted cycle."""
    return (first['memberships']==second['memberships'] and first['a_ids']==second['a_ids'] and
            first.get('ever_ids',())==second.get('ever_ids',()) and
            np.allclose(first['a_data'],second['a_data'],rtol=0,atol=settings['cycle_a_atol']) and
            np.allclose(first['lengths'],second['lengths'],rtol=0,atol=settings['cycle_length_atol_km']) and
            np.allclose(first['a_values'],second['a_values'],rtol=0,atol=settings['cycle_a_atol']) and
            np.allclose(first['times'],second['times'],rtol=0,atol=settings['cycle_time_atol_s']))


def ray_lengths_close(first,second,settings):
    m1,l1=ray_signature(first);m2,l2=ray_signature(second)
    return m1==m2 and np.allclose(l1,l2,rtol=settings['convergence_length_rtol'],
                                 atol=settings['convergence_length_atol_km'])


def a_close(first,second,settings):
    ids=np.union1d(first.affected_cells(),second.affected_cells())
    old=first.overlay_a(ids);new=second.overlay_a(ids)
    return bool(np.allclose(old,new,rtol=settings['convergence_a_rtol'],atol=settings['convergence_a_atol'])),\
        float(np.max(abs(old-new),initial=0.))
