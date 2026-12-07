"""Ray comparators and signed metrics on a common measured support."""
import numpy as np
from scipy.interpolate import RegularGridInterpolator

from .compute_kernels import ray_lengths


def distances(grid, source, station):
    direction = station-source
    values = []
    for cell in np.ndindex(grid.shape[:2]):
        low = np.asarray(cell)*grid.spacing[:2]
        high = low+grid.spacing[:2]
        corners = np.array([low, [low[0],high[1]], [high[0],low[1]], high])
        ray_t = (corners-source)@direction/(direction@direction)
        limit = np.clip(ray_t, 0, 1)
        a = np.linalg.norm(corners-(source+limit[:,None]*direction), axis=1).min()
        ends = np.stack((source, station))
        b = np.linalg.norm(ends-np.clip(ends, low, high), axis=1).min()
        with np.errstate(divide='ignore', invalid='ignore'):
            bounds = (np.stack((low,high))-source)/np.where(direction==0,1,direction)
        parallel_excluded = ((direction==0)&((source<low)|(source>high))).any()
        active = direction!=0
        intersects = not parallel_excluded and (
            max(0., bounds[:,active].min(axis=0).max()) <= min(1., bounds[:,active].max(axis=0).min()))
        values.append(0. if intersects else min(a,b))
    return np.asarray(values)


def select_voxels(distance, config, required=()):
    if config['pilot_voxels'] >= len(distance):
        return np.arange(len(distance))
    mandatory = np.union1d(np.flatnonzero(distance <= .25+1e-12), required).astype(int)
    # Stratify remaining cells by distance and sample evenly over the ordered range.
    remaining = np.setdiff1d(np.argsort(distance), mandatory)
    remaining = remaining[np.argsort(distance[remaining])]
    n = config['pilot_voxels']-len(mandatory)
    if n < 0:
        raise ValueError('too few voxels to cover the required near-ray geometry')
    choice = remaining[np.linspace(0,len(remaining)-1,n,dtype=int)]
    return np.union1d(mandatory, choice).astype(int)


def eikonal_path(slowness, dx, source, station):
    import skfmm

    axis = np.arange(len(slowness))*dx
    x, y = np.meshgrid(axis, axis, indexing='ij')
    phi = np.hypot(x-source[0], y-source[1])-dx
    travel = np.asarray(skfmm.travel_time(phi, 1/slowness, dx=dx, order=2))
    gradient = RegularGridInterpolator((axis,axis), np.stack(np.gradient(travel,dx),axis=-1))
    path = [station]
    step = dx/3
    for _ in range(int(6*axis[-1]/step)):
        point = path[-1]
        if np.linalg.norm(point-source) < 2*dx:
            path.append(source)
            return np.asarray(path[::-1]), travel
        g = gradient(point[None])[0]
        if np.linalg.norm(g) <= 1e-12:
            break
        midpoint = point-step/2*g/np.linalg.norm(g)
        g = gradient(midpoint[None])[0]
        path.append(point-step*g/np.linalg.norm(g))
    raise RuntimeError('Eikonal gradient path did not reach the source')


def metric(kernel, straight, distance, radii):
    valid = np.isfinite(kernel)
    k, s, d = [v[valid] for v in (kernel, straight, distance)]
    w = abs(k)
    total = w.sum()
    norm = np.linalg.norm(k)
    straight_norm = np.linalg.norm(s)
    result = dict(voxels=len(k), positive_km=k[k>0].sum(), negative_km=k[k<0].sum(),
                  negative_fraction=-k[k<0].sum()/total if total else np.nan,
                  mean_distance_km=(w@d)/total if total else np.nan,
                  rms_distance_km=np.sqrt(w@(d*d)/total) if total else np.nan,
                  cosine=(k@s)/(norm*straight_norm) if norm and straight_norm else np.nan,
                  relative_error=np.linalg.norm(k-s)/norm if norm else np.nan)
    for r in radii:
        inside = d <= r/1000+1e-12
        result[f'F_{r}m'] = w[inside].sum()/total if total else np.nan
        result[f'positive_F_{r}m'] = k[inside&(k>0)].sum()/result['positive_km'] if result['positive_km'] else np.nan
        result[f'negative_F_{r}m'] = k[inside&(k<0)].sum()/result['negative_km'] if result['negative_km'] else np.nan
    return result


def comparators(grid, forward, source, station):
    straight_path = np.stack((source,station))
    curved_path, travel = eikonal_path(forward.slowness, forward.dx, source, station)
    return {'straight': ray_lengths(straight_path, grid), 'eikonal': ray_lengths(curved_path, grid),
            'straight_path': straight_path, 'eikonal_path': curved_path, 'eikonal_time_s': travel}
