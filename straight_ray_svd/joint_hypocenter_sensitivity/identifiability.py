"""Separate data-identifiable directions from damping and nuisance tradeoffs."""
import numpy as np

from ..wave_kernel_inversion.svd_solver import contrasts


def spectrum(matrix,relative_cutoff=0.):
    u,s,vt = np.linalg.svd(matrix,full_matrices=False)
    threshold = max(matrix.shape)*np.finfo(float).eps*s[0] if s.size else 0
    numerical = s>threshold
    effective = numerical & (s>=relative_cutoff*s[0]) if s.size else numerical
    return u,s,vt,numerical,effective


def source_diagnostics(wave,geo,settings,out):
    rows = []
    for name,array in wave.items():
        group = out.create_group(name)
        for event,j in enumerate(array):
            history = group.create_group(f'event_{event}')
            scaled = np.c_[j*settings['source_scale_km'],np.full(len(j),settings['origin_scale_s'])]
            for mode,matrix in [('absolute_known_delay',scaled),
                                ('differential',contrasts(scaled[None])),
                                ('absolute_unknown_event_delay',np.c_[scaled,scaled[:,-1]])]:
                _,s,vt,num,_ = spectrum(matrix)
                v = vt[num].T
                projector = np.eye(matrix.shape[1])-v@v.T
                _,vectors = np.linalg.eigh(projector)
                cov = (v/s[num]**2)@v.T if num.any() else np.zeros_like(projector)
                sd = np.sqrt(np.diag(cov))
                corr = np.divide(cov,sd[:,None]*sd,out=np.zeros_like(cov),where=(sd[:,None]*sd)>0)
                data = history.create_group(mode)
                for key,value in dict(singular_values_s=s,numerical_null_projector=projector,
                                      null_directions=vectors[:,num.sum():],
                                      parameter_correlation=corr,scaled_J=matrix).items():
                    data[key] = value
                rows.append(dict(observable=name,event=event,mode=mode,numerical_rank=int(num.sum()),
                                 nullity=matrix.shape[1]-int(num.sum()),
                                 condition=float(s[num][0]/s[num][-1]) if num.any() else np.inf,
                                 x_rms_s_per_km=np.sqrt(np.mean(j[:,0]**2)),
                                 z_rms_s_per_km=np.sqrt(np.mean(j[:,1]**2)),
                                 spatial_gradient_rms_s_per_km=np.sqrt(np.mean(np.sum(j*j,axis=1))),
                                 relative_wave_eikonal_difference=np.linalg.norm(j-geo[event])/np.linalg.norm(geo[event]),
                                 xz_estimator_correlation=corr[0,1]))
    return rows


def joint_diagnostics(design,slow,source,settings,out):
    _,s,vt,num,eff = spectrum(design,settings['relative_cutoff'])
    n = design.shape[1]
    numeric_v = vt[num].T
    v = vt[eff].T
    sv = s[eff]
    damping_s = settings['damping_s']
    gain = sv/(sv**2+damping_s**2)
    resolution = (v*(gain*sv))@v.T
    data_projector = numeric_v@numeric_v.T
    covariance = (v*gain**2)@v.T
    sd = np.sqrt(np.maximum(0,np.diag(covariance)))
    corr = np.divide(covariance,sd[:,None]*sd,out=np.zeros_like(covariance),where=(sd[:,None]*sd)>0)
    for key,value in dict(singular_values_s=s,model_resolution=resolution,
                          undamped_data_projector=data_projector,numerical_null_space_projector=np.eye(n)-data_projector,
                          estimator_correlation=corr,scaled_joint_J=design).items():
        out[key] = value
    us,_,_,rank_source,_ = spectrum(source) if source.shape[1] else (None,None,None,np.zeros(0,dtype=bool),None)
    source_basis = us[:,rank_source] if us is not None else np.empty((len(design),0))
    projected = slow-source_basis@(source_basis.T@slow)
    if slow.shape[1]:
        # Use the joint design's roundoff floor to avoid counting the
        # numerically residual components of the eliminated source block.
        up,sp,vp = np.linalg.svd(projected,full_matrices=False)
        rank = sp>max(design.shape)*np.finfo(float).eps*s[0]
        floor = vp[rank].T
        out['slowness_after_eliminating_sources_J'] = projected
        out['slowness_projected_singular_values_s'] = sp
        out['slowness_projected_data_resolution'] = floor@floor.T
    else:
        rank = np.zeros(0,dtype=bool)
    info = dict(data_trace=float(np.trace(data_projector)),damped_trace=float(np.trace(resolution)),
                source_rank=int(rank_source.sum()),slowness_rank_after_source_elimination=int(rank.sum()))
    if slow.shape[1] and source.shape[1]:
        # Apply an x displacement of 10 m at the first event, then find its
        # minimum-norm compensating voxel perturbation in the linearization.
        offset = np.zeros(source.shape[1])
        offset[0] = .01/settings['source_scale_km']
        change = source@offset
        correction = np.linalg.lstsq(slow,-change,rcond=None)[0]
        residual = change+slow@correction
        out['source_tradeoff_scaled_slowness'] = correction
        info.update(tradeoff_source_x_m=10.,tradeoff_uncompensated_rms_s=np.sqrt(np.mean(change**2)),
                    tradeoff_compensated_rms_s=np.sqrt(np.mean(residual**2)),
                    tradeoff_slowness_rms_s_per_km=np.sqrt(np.mean(correction**2))*settings['slowness_scale_s_per_km'])
    out.attrs.update(info)
    return info
