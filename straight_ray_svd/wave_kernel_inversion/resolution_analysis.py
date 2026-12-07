"""Resolution and slowness metrics with explicit voxel scopes."""
import numpy as np


def resolution_stats(inversion, fit):
    diagonal = fit['resolution_diagonal']
    threshold = (max(len(inversion.u),len(inversion.active))*np.finfo(float).eps*inversion.s[0]
                 if inversion.s.size else 0.)
    return dict(numerical_rank=fit['numerical_rank'],effective_rank=fit['effective_rank'],
                numerical_nullity=fit['numerical_nullity'],effective_nullity=fit['nullity'],
                numerical_threshold_km=threshold,condition=fit['condition'],resolution_trace=diagonal.sum(),
                **{f'resolution_gt_{r}':int((diagonal>r).sum()) for r in (.1,.25,.5,.75,.9)})


def errors(model, truth, mask):
    delta = model[mask]-truth[mask]
    if not len(delta):
        return dict(voxels=0,relative_error_percent=np.nan,rmse_s_per_km=np.nan)
    return dict(voxels=len(delta),relative_error_percent=100*np.linalg.norm(delta)/np.linalg.norm(truth[mask]),
                rmse_s_per_km=np.sqrt(np.mean(delta**2)))
