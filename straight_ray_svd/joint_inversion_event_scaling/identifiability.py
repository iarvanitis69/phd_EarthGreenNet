"""SVD ranks before regularization, source projection and voxel coverage."""
import numpy as np
from scipy.linalg import solve
from scipy.stats import spearmanr

from ..joint_hypocenter_sensitivity.identifiability import spectrum


def theoretical_table(counts):
    return [dict(events=n,equations=7*n,joint_unknowns=144+2*n,
                 maximum_joint_rank=min(7*n,144+2*n),
                 maximum_projected_slowness_rank=min(144,5*n)) for n in counts]


def diagnostics(design,slow,source,smoother,variant,settings,group):
    u,s,vt,num,keep=spectrum(design,variant.cutoff)
    ref=s[0]
    p=design.shape[1]
    numeric=vt[num].T
    retained=vt[keep].T
    source_u,source_s,_,source_num,_=spectrum(source) if source.shape[1] else (
        np.empty((len(design),0)),np.empty(0),None,np.zeros(0,dtype=bool),None)
    basis=source_u[:,source_num]
    projected=slow-basis@(basis.T@slow)
    _,ps,pvt=np.linalg.svd(projected,full_matrices=False)
    threshold=max(design.shape)*np.finfo(float).eps*ref
    projected_num=ps>threshold
    projected_keep=projected_num & (ps>=settings['relative_cutoff']*ps[0])
    measured=(retained*s[keep]**2)@retained.T
    if variant.smoothing:
        penalty=variant.damping**2*np.eye(p)+smoother.T@smoother
        resolution=solve(measured+penalty,measured,assume_a='pos')
    else:
        attenuation=s[keep]**2/(s[keep]**2+variant.damping**2)
        resolution=(retained*attenuation)@retained.T
    projector=numeric@numeric.T
    pv=pvt[projected_num].T
    pr=pvt[projected_keep].T
    projected_data=pv@pv.T
    projected_effective=pr@pr.T
    for name,value in dict(scaled_joint_jacobian=design,scaled_slowness_projected_jacobian=projected,
                           joint_singular_values_s=s,source_singular_values_s=source_s,
                           projected_singular_values_s=ps,model_resolution=resolution,
                           joint_data_resolution=projector,joint_null_projector=np.eye(p)-projector,
                           projected_data_resolution=projected_data,
                           projected_effective_resolution=projected_effective).items():
        group.create_dataset(name,data=value,compression='gzip' if value.size else None,shuffle=bool(value.size))
    diagonal=np.diag(resolution)[:slow.shape[1]]
    projected_diag=np.diag(projected_effective)
    threshold_res=settings['resolution_threshold']
    stats=dict(joint_rank=int(num.sum()),joint_effective_rank=int(keep.sum()),joint_nullity=p-int(num.sum()),
               joint_effective_nullity=p-int(keep.sum()),source_rank=int(source_num.sum()),
               projected_rank=int(projected_num.sum()),projected_effective_rank=int(projected_keep.sum()),
               projected_nullity=slow.shape[1]-int(projected_num.sum()),
               joint_condition=float(s[0]/s[num][-1]),
               projected_condition=float(ps[0]/ps[projected_num][-1]) if projected_num.any() else np.inf,
               machine_threshold_s=threshold,joint_resolution_trace=np.trace(resolution),
               slowness_resolution_trace=diagonal.sum(),projected_resolution_trace=projected_diag.sum(),
               slowness_resolved_voxels=int((diagonal>=threshold_res).sum()),
               projected_resolved_voxels=int((projected_diag>=threshold_res).sum()),
               source_absorbed_slowness_energy_fraction=float(np.linalg.norm(basis.T@slow)**2/np.linalg.norm(slow)**2))
    thresholds=[]
    for rcond in settings['relative_thresholds']:
        # Each relative rank is referenced to its own largest singular value.
        thresholds.append(dict(relative_threshold=rcond,joint_rank=int((s>=rcond*s[0]).sum()),
                               source_rank=int((source_s>=rcond*source_s[0]).sum()) if source_s.size else 0,
                               projected_slowness_rank=int((ps>=max(threshold,rcond*ps[0])).sum())))
    return stats,thresholds,diagonal,projected_diag


def coverage(moments,delta,diagonal,projected,threshold):
    lengths=moments[...,0]
    events=np.count_nonzero(lengths.sum(axis=1)>1e-12,axis=0)
    total=lengths.sum(axis=(0,1))
    # Axial directions: 0 means collinear, 1 means balanced orientation.
    axial=np.hypot(moments[...,1].sum(axis=(0,1)),moments[...,2].sum(axis=(0,1)))
    angular=np.full(total.shape,np.nan)
    active=total>1e-12
    angular[active]=np.clip(1-axial[active]/total[active],0,1)
    rows=[dict(voxel=i,active=bool(active[i]),events_crossing=events[i],length_km=total[i],
               direction_diversity=angular[i],model_resolution=diagonal[i],projected_resolution=projected[i],
               resolved=bool(projected[i]>=threshold),absolute_error_s_per_km=abs(delta[i]))
          for i in range(len(events))]
    correlations=[]
    for name,values in [('events_crossing',events),('length_km',total),('direction_diversity',angular),
                        ('projected_resolution',projected)]:
        take=active&np.isfinite(values)
        rho=spearmanr(values[take],abs(delta[take])).statistic if np.unique(values[take]).size>1 else np.nan
        correlations.append(dict(metric=name,active_voxels=int(take.sum()),spearman_absolute_error=rho))
    return rows,correlations
