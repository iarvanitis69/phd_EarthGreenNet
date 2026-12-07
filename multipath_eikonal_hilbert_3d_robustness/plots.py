"""Static scientific figures assembled from completed phase archives."""
import csv
from pathlib import Path

import h5py
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def read(root,name):
    with (root/name).open() as f:
        return list(csv.DictReader(f))


def save(fig,root,name):
    fig.savefig(root/name,dpi=150,bbox_inches='tight')
    plt.close(fig)


def maps(root, a, c, ranges, e):
    xyz=a['centers_km'][:]
    truth=a['single'][:]
    ref=a['reference_s_per_km'][:]
    estimate=c['single_runs/500/1/model'][:]
    width=ranges['single_runs/range_s_per_km'][:]
    values=((truth/ref-1)*100,(estimate/ref-1)*100,(estimate-truth)/ref*100,width/ref*100)
    titles=('True perturbation (%)','Recovered perturbation (%)','Error (% of reference)','Local admissible width (% of reference)')
    fig=plt.figure(figsize=(12,9),layout='constrained')
    for i,(v,title) in enumerate(zip(values,titles)):
        ax=fig.add_subplot(2,2,i+1,projection='3d')
        keep=abs(v)>.15
        first, last=(-16,16) if i<3 else (0,40)
        im=ax.scatter(*xyz[keep].T,c=v[keep],s=4,alpha=.52,depthshade=False,
                      cmap='RdBu_r' if i<3 else 'viridis',vmin=first,vmax=last)
        ax.set(xlabel='X (km)',ylabel='Y (km)',zlabel='Z (km)',title=title,
               xlim=(0,100),ylim=(0,100),zlim=(0,25),box_aspect=(4,4,1.3))
        fig.colorbar(im,ax=ax,shrink=.55)
    save(fig,root,'fields_3d.png')
    fig=plt.figure(figsize=(12,5),layout='constrained')
    pairs=a['pairs'][:]
    stations=a['stations_km'][:]
    sources=a['catalog_sources_km'][:]
    displaced=a['single_runs/spatial/random/2000/sources_km'][:]
    base='single_runs/spatial'
    for k,(sites,path,title) in enumerate([
        (sources,base+'/zero/routes','Recorded hypocenters'),
        (displaced,base+'/random/2000/routes','2 km source shifts')
    ]):
        ax=fig.add_subplot(1,2,k+1,projection='3d')
        for q in range(3):
            i,j=pairs[q]
            legs=a[f'{path}/{q}']
            for name in sorted(set(legs)-{'time_s'}):
                nodes=legs[name+'/nodes'][:]
                line=np.vstack((sites[i],xyz[nodes],stations[j]))
                ax.plot(*line.T,alpha=.8)
            ax.scatter(*sites[i],c='k',s=14)
            ax.scatter(*stations[j],c='k',marker='^',s=14)
        ax.set(xlabel='X (km)',ylabel='Y (km)',zlabel='Z (km)',title=title,
               xlim=(20,85),ylim=(20,85),zlim=(0,25),box_aspect=(3,3,1.5))
    save(fig,root,'paths_3d.png')
    fig=plt.figure(figsize=(10,5),layout='constrained')
    sizes=(10,200)
    cap=max(np.max(e[f'single_runs/{n}/std'][:])*1000 for n in sizes)
    for k,n in enumerate(sizes):
        ax=fig.add_subplot(1,2,k+1,projection='3d')
        std=1000*e[f'single_runs/{n}/std'][:]
        keep=std>.01
        image=ax.scatter(*xyz[keep].T,c=std[keep],s=7,cmap='magma',vmin=0,vmax=cap,depthshade=False)
        ax.set(xlabel='X (km)',ylabel='Y (km)',zlabel='Z (km)',title=f'{n} events · 500 m shifts',
               xlim=(0,100),ylim=(0,100),zlim=(0,25),box_aspect=(4,4,1.3))
    fig.colorbar(image,ax=fig.axes,shrink=.6,label='Empirical slowness std (ms/km)')
    save(fig,root,'empirical_spread_3d.png')
    fig,ax=plt.subplots(figsize=(7,4),layout='constrained')
    for n in (2,5,10,20,50,100,200):
        path=f'single_runs/{n}/0/singular_values'
        if path in e:
            s=e[path][:]
            ax.semilogy(np.arange(len(s))+1,np.where(s>0,s,np.nan),label=str(n))
    ax.set(xlabel='Singular value index',ylabel='Projected singular value (s)')
    ax.legend(title='Events',ncol=2)
    save(fig,root,'singular_values.png')


def summaries(root):
    fig,axes=plt.subplots(1,3,figsize=(13,4),layout='constrained')
    for medium,ls in [('single','-'),('multiple','--')]:
        rows=read(root,f'spatial_{medium}.csv')
        for d in ('x','y','z','random'):
            r=[row for row in rows if row['direction']==d]
            axes[0].plot([int(row['radius_m']) for row in r],
                         [float(row['differential_rms_ms']) for row in r],
                         ls,label=f'{medium} {d}')
        inv=read(root,'c.csv')
        for joint in ('True','False'):
            r=[row for row in inv if row['medium']==medium and row['joint']==joint]
            axes[1].plot([int(row['radius_m']) for row in r],
                         [float(row['relative_l2_percent']) for row in r],
                         ls+'o',label=f"{medium} {'joint' if joint=='True' else 'fixed'}")
    rows=read(root,'e.csv')
    n=sorted({int(r['events']) for r in rows})
    with h5py.File(root/'e.h5') as archive:
        std=[1000*np.sqrt(np.mean(archive[f'single_runs/{k}/std'][:]**2)) for k in n]
    axes[2].plot(n,std,'o-')
    axes[0].set(xlabel='Source shift (m)',ylabel='Differential peak RMS (ms)')
    axes[1].set(xlabel='Source shift (m)',ylabel='Slowness relative L2 (%)')
    axes[2].set(xlabel='Events',ylabel='Across-draw voxel RMS spread (ms/km)',xscale='log')
    for ax in axes[:2]:
        ax.legend(fontsize=7)
    for ax in axes:
        ax.grid(alpha=.2)
    save(fig,root,'robustness.png')
    rows=read(root,'d.csv')
    amp=sorted({int(r['amplitude_percent']) for r in rows})
    phase=sorted({int(r['phase_deg']) for r in rows})
    heat=np.full((len(amp),len(phase)),np.nan)
    for i,a in enumerate(amp):
        for j,b in enumerate(phase):
            values=[float(r['relative_l2_percent']) for r in rows if int(r['amplitude_percent'])==a
                    and int(r['phase_deg'])==b and r['style']=='independent' and float(r['noise_sigma'])==0]
            if values:
                heat[i,j]=np.mean(values)
    fig,ax=plt.subplots(figsize=(7,4),layout='constrained')
    image=ax.imshow(np.ma.masked_invalid(heat),origin='lower',aspect='auto',cmap='viridis')
    ax.set(xticks=range(len(phase)),xticklabels=phase,yticks=range(len(amp)),yticklabels=amp,
           xlabel='Individual phase perturbation (degrees)',ylabel='Amplitude perturbation (%)')
    for i,j in zip(*np.where(np.isfinite(heat))):
        ax.text(j,i,f'{heat[i,j]:.2f}',color='white' if heat[i,j] < np.nanmean(heat) else 'black',ha='center',va='center')
    fig.colorbar(image,ax=ax,label='Mean relative L2 error (%)')
    save(fig,root,'amplitude_phase.png')


def main():
    root=Path(__file__).parent/'results'
    with h5py.File(root/'ab.h5') as a,h5py.File(root/'c.h5') as c,h5py.File(root/'ranges.h5') as r,h5py.File(root/'e.h5') as e:
        maps(root,a,c,r,e)
    summaries(root)


if __name__=='__main__':
    main()
