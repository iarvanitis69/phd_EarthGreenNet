"""Profiled origin-time loss and local map geometry."""
import numpy as np
from scipy.ndimage import label,minimum_filter

from .observations import OBS
from ..wave_kernel_inversion.svd_solver import contrasts


def score_surface(fields,picks,width):
    projected = contrasts(fields).reshape(len(fields),fields.shape[1]-1)
    rms = np.sqrt(np.mean((projected-contrasts(picks[None]))**2,axis=1))
    return rms.reshape(width,width)


def summarize(surface,axis,step,rise):
    i,j = np.unravel_index(surface.argmin(),surface.shape)
    low = surface<=surface[i,j]+rise
    regions,_ = label(low)
    component = regions==regions[i,j]
    area = component.sum()*step**2
    # Count distinct interior local minima, including each connected plateau once.
    candidates = surface==minimum_filter(surface,size=3)
    candidates[[0,-1],:] = False
    candidates[:,[0,-1]] = False
    _,count = label(candidates)
    hessian = np.full((2,2),np.nan)
    f = surface**2
    if 0<i<len(axis)-1 and 0<j<len(axis)-1:
        hessian[0,0] = (f[i+1,j]+f[i-1,j]-2*f[i,j])/step**2
        hessian[1,1] = (f[i,j+1]+f[i,j-1]-2*f[i,j])/step**2
        hessian[0,1] = hessian[1,0] = (f[i+1,j+1]+f[i-1,j-1]-f[i+1,j-1]-f[i-1,j+1])/(4*step**2)
    return dict(minimum_s=surface[i,j],min_dx_m=1000*axis[i],min_dz_m=1000*axis[j],
                location_error_m=1000*np.hypot(axis[i],axis[j]),low_loss_area_km2=area,
                equivalent_radius_m=1000*np.sqrt(area/np.pi),interior_local_minima=count,
                boundary_minimum=not np.isfinite(hessian).all(),
                curvature_x_s2_per_km2=hessian[0,0],curvature_z_s2_per_km2=hessian[1,1],
                curvature_cross_s2_per_km2=hessian[0,1])


def maps(models,truth,sources,picks,settings,out):
    step = settings['map_spacing_km']
    n = round(settings['map_radius_km']/step)
    axis = np.arange(-n,n+1)*step
    delta = np.stack(np.meshgrid(axis,axis,indexing='ij'),axis=-1).reshape(-1,2)
    out['offset_km'] = axis
    rows = []
    for name,model in [('true',truth),('reference',models.reference)]:
        surfaces = []
        for i,source in enumerate(sources):
            fields = models.times(model,source+delta)
            event_surfaces = []
            for j,observable in enumerate(OBS):
                surface = score_surface(fields,picks[i,:,j],len(axis))
                rows.append(dict(model=name,event=i,observable=observable,source_x_km=source[0],
                                 source_z_km=source[1],**summarize(surface,axis,step,settings['map_low_loss_increment_s'])))
                event_surfaces.append(surface)
            surfaces.append(event_surfaces)
        out[name] = surfaces
    return rows
