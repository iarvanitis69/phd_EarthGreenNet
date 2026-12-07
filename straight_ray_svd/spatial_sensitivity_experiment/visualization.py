"""Signed kernel maps with a shared scale and explicit unsampled cells."""
import h5py
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def plot_case(folder, path, config, shared_limit=None):
    nominal = config['window_cycles'].index(config['nominal_window_cycles'])
    with h5py.File(path) as archive:
        source, station = archive['source_km'][:], archive['station_km'][:]
        straight, eikonal = archive['straight_path'][:], archive['eikonal_path'][:]
        shape = (round(config['domain_km']/archive.attrs['voxel_km']),)*2
        nodal = archive['nodal_slowness_s_per_km'][:]
        maps = list(archive['kernels_km'][nominal]) + [archive[key][:] for key in ('straight','eikonal')]
    names = ('P arrival', 'Amplitude peak', 'Envelope peak', 'Energy centroid', 'Straight ray', 'Eikonal ray')
    domain = config['domain_km']
    limit = shared_limit if shared_limit is not None else max(np.nanmax(abs(data)) for data in maps)
    scale = plt.get_cmap('RdBu_r').with_extremes(bad='.8')
    variants = ((False,'kernels_physical.png'),(True,'kernels_normalized.png'))
    for normalized, filename in variants[:1] if shared_limit is not None else variants:
        fig, axes = plt.subplots(2, 4, figsize=(14, 7.5), sharex=True, sharey=True, layout='constrained')
        panels = list(axes.flat)
        fig.colorbar(panels[0].imshow(nodal.T, origin='lower', extent=(0,domain,0,domain),
                                     cmap='viridis'), ax=panels[0], shrink=.8, label='Slowness (s/km)')
        panels[0].set_title('True slowness')
        for axis, data, name in zip(panels[1:],maps,names):
            values = data/max(np.nanmax(abs(data)),np.finfo(float).tiny) if normalized else data
            cap = 1. if normalized else limit
            image = axis.imshow(values.reshape(shape).T,origin='lower',extent=(0,domain,0,domain),
                                cmap=scale,vmin=-cap,vmax=cap)
            axis.set_title(name)
        fig.colorbar(image, ax=panels[1:7], shrink=.8, label='K / max |K|' if normalized else 'Kernel (km)')
        lines = np.arange(shape[0]+1)*config['voxel_km']
        for axis in panels[:7]:
            axis.vlines(lines,0,domain,color='k',alpha=.13,linewidth=.45)
            axis.hlines(lines,0,domain,color='k',alpha=.13,linewidth=.45)
            axis.plot(*straight.T,'k--',linewidth=1,label='Straight ray')
            axis.plot(*eikonal.T,color='#ff9f00',linewidth=.9,label='Eikonal ray')
            axis.scatter(*source,marker='*',c='black',s=48,label='Source')
            axis.scatter(*station,marker='v',c='black',s=30,label='Receiver')
            axis.set(xlim=(0,domain),ylim=(0,domain),aspect='equal')
            axis.set_xticks(np.arange(5))
            axis.set_yticks(np.arange(5))
        handles, labels = panels[0].get_legend_handles_labels()
        panels[7].legend(handles, labels, loc='center', frameon=False)
        panels[7].axis('off')
        fig.supxlabel('x (km)')
        fig.supylabel('y (km)')
        fig.savefig(folder/filename, dpi=135)
        plt.close(fig)
