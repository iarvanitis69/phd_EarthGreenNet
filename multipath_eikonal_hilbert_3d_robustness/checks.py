"""Numerical audit of an archived run, including ray geometry stationarity."""
from pathlib import Path
import h5py
import numpy as np
from earthgreen.eikonal_data import Geometry
from .model import voxel_lengths, peak
from .run import csv_rows


def curve_checks(root):
    """Use exact 3D segment integrals for a local graph-direction stress test."""
    rows=[]
    with h5py.File(root/'ab.h5') as f:
        grid=Geometry(tuple(f['shape'][:]),f['origin_km'][:],f['spacing_km'][:],{}, {})
        xyz,origins,stations,pairs=[f[k][:] for k in ('centers_km','catalog_sources_km','stations_km','pairs')]
        for medium in ('single','multiple'):
            model=f[medium][:]
            g=f[f'{medium}_runs/spatial/zero/routes']
            for row in g:
                i=int(row)
                e,s=pairs[i]
                tau=g[row]['time_s'][:]
                th,weights,margin=peak(tau,float(f.attrs['frequency_hz']))
                for j,leg_time in enumerate(tau):
                    leg=g[f'{row}/{j}']
                    nodes=leg['nodes'][:]
                    vertices=np.vstack((origins[e],xyz[nodes],stations[s]))
                    values=leg['length_km'][:]
                    np.testing.assert_allclose(values.sum(),np.linalg.norm(np.diff(vertices,axis=0),axis=1).sum(),atol=1e-10)
                    np.testing.assert_allclose(values @ model[leg['voxels'][:]],leg_time,atol=1e-10)

                    def travel(a,b):
                        ids,l=voxel_lengths(a,b,grid)
                        return model[ids] @ l
                    gain=0.
                    for prev,v,after in zip(vertices[:-2],vertices[1:-1],vertices[2:]):
                        initial=travel(prev,v)+travel(v,after)
                        for offset in .1*np.vstack((np.eye(3),-np.eye(3))):
                            trial=v+offset
                            gain=max(gain,initial-travel(prev,trial)-travel(trial,after))
                    rows.append(dict(medium=medium,pair=i,branch=j,delay_ms=1000*(leg_time-tau[0]),
                                     peak_ms=1000*th,peak_delay_weight=weights[j],peak_margin=margin,
                                     max_single_vertex_100m_gain_ms=1000*gain))
    csv_rows(root/'route_geometry_check.csv',rows)


def verify_archives(root):
    for phase in ('c','d','e','ranges','wave'):
        with h5py.File(root/f'{phase}.h5') as archive:
            ref=archive['reference_s_per_km'][:]
            count=0
            def check(name,item):
                nonlocal count
                if isinstance(item,h5py.Dataset) and name.endswith('/model'):
                    model=item[:]
                    assert len(model)==16000 and np.all(np.isfinite(model))
                    assert np.all(model>=.8*ref-1e-12) and np.all(model<=1.2*ref+1e-12)
                    history=item.parent['history_step_rms_route_change_linearization_error'][:]
                    assert np.all(np.diff(history[:,1])<0)
                    d=abs(item.parent['observations_s'][:]-item.parent['fit_absolute_s'][:])
                    np.testing.assert_allclose(1000*np.sqrt(np.mean(d*d)),item.parent.attrs['waveform_peak_rmse_ms'],atol=1e-7)
                    count+=1
            archive.visititems(check)
            print(phase,count)


if __name__=='__main__':
    root=Path(__file__).parent/'results'
    if not (root/'route_geometry_check.csv').exists():
        curve_checks(root)
    verify_archives(root)
