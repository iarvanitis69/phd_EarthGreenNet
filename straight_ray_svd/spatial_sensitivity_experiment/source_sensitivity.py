"""Compare signed maps on identical sampled voxel masks."""
import numpy as np


def moved_sources(source, config):
    for radius in config['displacements_m']:
        for direction in config['directions']:
            unit = np.asarray(direction)/np.linalg.norm(direction)
            yield radius, direction, source+unit*radius/1000


def compare(baseline, moved, grid, d0, d1):
    valid = np.isfinite(baseline)&np.isfinite(moved)
    a, b = baseline[valid], moved[valid]
    centers = (np.indices(grid.shape[:2]).reshape(2,-1).T+.5)*grid.spacing[:2]
    centers = centers[valid]
    wa, wb = abs(a), abs(b)
    if not wa.sum() or not wb.sum():
        return dict(common_voxels=len(a), pearson=np.nan, cosine=np.nan,
                    relative_norm_change=np.nan, centroid_shift_km=np.nan,
                    rms_distance_change_km=np.nan, top10_overlap=np.nan)
    top_a, top_b = [set(np.argsort(-w,kind='stable')[:10]) for w in (wa,wb)]
    ra, rb = [np.sqrt(w@(d[valid]**2)/w.sum()) for w,d in ((wa,d0),(wb,d1))]
    ga, gb = [(w@centers)/w.sum() for w in (wa,wb)]
    return dict(common_voxels=len(a), pearson=np.corrcoef(a,b)[0,1] if a.std() and b.std() else np.nan,
                cosine=(a@b)/(np.linalg.norm(a)*np.linalg.norm(b)),
                relative_norm_change=np.linalg.norm(b)/np.linalg.norm(a)-1,
                centroid_shift_km=np.linalg.norm(gb-ga), centroid_dx_km=gb[0]-ga[0], centroid_dy_km=gb[1]-ga[1],
                baseline_rms_distance_km=ra, moved_rms_distance_km=rb, rms_distance_change_km=rb-ra,
                top10_overlap=len(top_a&top_b)/min(len(top_a),len(top_b)))
