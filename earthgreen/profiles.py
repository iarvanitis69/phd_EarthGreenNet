"""Reference slowness from the velocity model and study-area coordinates."""
import numpy as np
import yaml


def velocity_slowness(config_path, local_z):
    config = yaml.safe_load(config_path.read_text())
    selection = config['velocity_model']
    model = config[selection] if isinstance(selection, str) else selection
    edges = np.asarray(model['depth_bin_edges_km'], dtype=float)
    vp = np.asarray(model['Vp'], dtype=float)
    if (edges.ndim != 1 or len(edges) < 2 or vp.shape != (len(edges) - 1,)
            or not np.isfinite(edges).all() or not np.isfinite(vp).all()
            or (np.diff(edges) <= 0).any() or (vp <= 0).any()):
        raise ValueError('Invalid velocity model layer boundaries or Vp (km/s).')
    corners = config['STUDY_AREA']['corners']
    def z_at(name):
        local = corners[name]['local']
        return float(local.get('z_km', local.get('z'))) if isinstance(local, dict) else float(local[2])
    bottom_z, top_z = z_at('bottom_SW'), z_at('top_SW')
    bottom_depth = float(corners['bottom_SW']['geo'][2])
    top_depth = float(corners['top_SW']['geo'][2])
    if not np.isfinite([bottom_z, top_z, bottom_depth, top_depth]).all() or abs(top_z - bottom_z) < 1e-9:
        raise ValueError('Invalid study area vertical coordinates.')
    local_z = np.asarray(local_z, dtype=float)
    if (not np.isfinite(local_z).all() or (local_z < min(bottom_z, top_z)).any()
            or (local_z > max(bottom_z, top_z)).any()):
        raise ValueError('Voxel z lies outside the study area.')
    depth = bottom_depth + (local_z - bottom_z) / (top_z - bottom_z) * (top_depth - bottom_depth)
    if (depth < edges[0]).any() or (depth > edges[-1]).any():
        raise ValueError('Velocity model does not cover voxel depths.')
    indices = np.minimum(np.searchsorted(edges[1:], depth, side='right'), len(vp) - 1)
    reference = 1. / vp[indices]
    metadata = dict(name=selection if isinstance(selection, str) else 'inline',
                    depth_bin_edges_km=edges.tolist(), Vp_km_s=vp.tolist(),
                    local_z_bottom_km=bottom_z, local_z_top_km=top_z,
                    depth_bottom_km=bottom_depth, depth_top_km=top_depth,
                    relative_slowness_bounds=0.2)
    return (0.8 * reference, 1.2 * reference, reference), metadata
