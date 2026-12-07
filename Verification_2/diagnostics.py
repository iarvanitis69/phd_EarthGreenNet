"""Physical Jacobian, numerical null spaces and truth-only post-fit metrics."""
from __future__ import annotations

import numpy as np
from scipy.linalg import svdvals
from scipy.sparse import csr_matrix


def physical_jacobian(hypotheses:np.ndarray,stations:np.ndarray,mask:np.ndarray,velocity:float)->np.ndarray:
    """Rows are observed arrivals; columns are physical X/Y/Z/t0 and shared V."""
    events,sensors=np.nonzero(mask)
    delta=hypotheses[events,:3]-stations[sensors];distance=np.linalg.norm(delta,axis=1)
    jac=np.zeros((len(events),4*len(hypotheses)+1))
    for axis in range(3):
        jac[np.arange(len(events)),4*events+axis]=delta[:,axis]/np.maximum(distance,1e-14)/velocity
    jac[np.arange(len(events)),4*events+3]=1.
    jac[:,-1]=-distance/velocity**2
    return jac


def rank_diagnostics(hypotheses,stations,mask,velocity,regions,relative_tolerance):
    """Report all 401 singular values, including the missing m<401 null values.

    Physical units are km, s and km/s. A second spectrum scales columns by the
    frozen search radii/time half-widths and V half-range (2.5 km/s).
    """
    jac=physical_jacobian(hypotheses,stations,mask,velocity)
    scales=np.r_[np.array([[r.radius]*3+[(r.time_upper-r.time_lower)/2] for r in regions]).ravel(),2.5]
    raw=svdvals(jac,check_finite=False);scaled=svdvals(jac*scales,check_finite=False)
    raw=np.pad(raw,(0,jac.shape[1]-len(raw)));scaled=np.pad(scaled,(0,jac.shape[1]-len(scaled)))
    tolerance=max(jac.shape)*np.finfo(float).eps*raw[0]
    numerical=int(np.sum(raw>tolerance));practical=int(np.sum(scaled>scaled[0]*relative_tolerance))
    # Remove each event's nuisance columns to assess local shared-speed information.
    information=0.
    for event in range(len(hypotheses)):
        block=jac[np.flatnonzero(np.nonzero(mask)[0]==event)]
        nuisance=block[:,4*event:4*event+4];speed=block[:,-1]
        projected=speed-nuisance@np.linalg.lstsq(nuisance,speed,rcond=None)[0]
        information+=float(projected@projected)
    return dict(numerical_rank=numerical,nullity=jac.shape[1]-numerical,
                practical_scaled_rank=practical,practical_scaled_nullity=jac.shape[1]-practical,
                rank_tolerance=float(tolerance),scaled_relative_tolerance=relative_tolerance,
                largest_singular_value=float(raw[0]),smallest_singular_value=float(raw[-1]),
                scaled_smallest_singular_value=float(scaled[-1]),profiled_velocity_information=information),raw,scaled,jac


def metrics(hypotheses,velocity,observed,stations,mask,truth,regions):
    """Truth is used here only AFTER fitting, never for starts or model selection."""
    prediction=hypotheses[:,3,None]+np.linalg.norm(hypotheses[:,None,:3]-stations[None],axis=2)/velocity
    residual=(prediction-observed)[mask];sse=float(residual@residual)
    error=1000*np.linalg.norm(hypotheses[:,:3]-truth[:,:3],axis=1);time=1000*(hypotheses[:,3]-truth[:,3])
    sphere=sum(np.linalg.norm(h[:3]-r.center)>r.radius-1e-5 for h,r in zip(hypotheses,regions))
    box=sum(np.any(h[:3]-r.lower<1e-5) or np.any(r.upper-h[:3]<1e-5) for h,r in zip(hypotheses,regions))
    temporal=sum(min(h[3]-r.time_lower,r.time_upper-h[3])<1e-6 for h,r in zip(hypotheses,regions))
    return dict(velocity_km_s=float(velocity),slowness_s_km=float(1/velocity),
                velocity_error_percent=float(100*abs(velocity-5)/5),
                slowness_error_percent=float(100*abs(1/velocity-.2)/.2),
                total_loss_s2=sse,arrival_rmse_ms=float(1000*np.sqrt(sse/mask.sum())),
                mean_hypocenter_error_m=float(error.mean()),median_hypocenter_error_m=float(np.median(error)),
                max_hypocenter_error_m=float(error.max()),origin_rmse_ms=float(np.sqrt(np.mean(time**2))),
                origin_mae_ms=float(np.mean(abs(time))),active_sphere_bounds=int(sphere),
                active_domain_bounds=int(box),active_time_bounds=int(temporal)),prediction,error,time
