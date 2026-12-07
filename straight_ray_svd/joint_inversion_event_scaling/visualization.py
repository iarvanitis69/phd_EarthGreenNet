"""Common-scale Phase A plots and descriptive paired comparisons."""
from contextlib import ExitStack
from itertools import combinations
import csv

import h5py
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from ..joint_hypocenter_sensitivity.observations import OBS


def save(fig,path):
    fig.savefig(path,dpi=145,bbox_inches='tight')
    plt.close(fig)


def prep(root):
    with (root/'fits.csv').open() as stream:
        return list(csv.DictReader(stream))


def scaling_plot(data,root):
    metrics=[('relative_slowness_error_percent','Relative slowness error (%)'),
             ('position_rms_m','Location RMS (m)'),
             ('acoustic_test_P_rmse_ms','Acoustic test P (ms)'),
             ('projected_rank','Projected numerical rank'),
             ('projected_effective_rank','Projected effective rank'),
             ('joint_nullity','Numerical nullity'),
             ('projected_resolved_voxels','Voxels with projected diagonal ≥ 0.25'),
             ('source_absorbed_slowness_energy_fraction','Slowness energy in source subspace'),
             ('elapsed_s','Fit time (s)')]
    baseline=[r for r in data if r['variant']=='bounded_damped']
    fig,axes=plt.subplots(3,3,figsize=(12,10),layout='constrained')
    for axis,(key,label) in zip(axes.flat,metrics):
        for j,observable in enumerate(OBS):
            for mode,style in [('joint','-'),('slowness',':')]:
                rows=sorted((r for r in baseline if r['observable']==observable and r['mode']==mode),
                            key=lambda r:int(r['events']))
                axis.plot([int(r['events']) for r in rows],[float(r[key]) for r in rows],style+'o',
                          label=observable if mode=='joint' else None,color=f'C{j}',markersize=3)
        if key=='projected_rank':
            n=sorted({int(r['events']) for r in baseline})
            axis.plot(n,[min(144,5*x) for x in n],'k--',linewidth=.8,label='joint upper bound')
        axis.set(xlabel='Events',ylabel=label)
        axis.grid(alpha=.25)
    axes[0,0].legend(fontsize=8,ncol=2)
    fig.suptitle('Gaussian Phase A | solid: joint, dotted: fixed hypocentres')
    save(fig,root/'event_scaling.png')


def maps_and_spectra(root):
    paths=sorted(root.glob('n[0-9][0-9][0-9]/results.h5'))
    wanted=[p for p in paths if int(p.parent.name[1:]) in (5,29,100)] or paths
    with ExitStack() as stack:
        archives=[stack.enter_context(h5py.File(path)) for path in wanted]
        titles=[int(f.attrs['events']) for f in archives]
        dataset=stack.enter_context(h5py.File(root/'dataset.h5'))
        truth=dataset['S_true_voxels_s_per_km'][:]
        fig,axes=plt.subplots(2,len(archives),figsize=(4*len(archives),7),squeeze=False,layout='constrained')
        for col,(n,f) in enumerate(zip(titles,archives)):
            for mode,row in [('joint',0),('slowness',1)]:
                axis=axes[row,col]
                for i,obs in enumerate(OBS):
                    group=f[f'{mode}/{obs}/bounded_damped/svd']
                    joint=group['joint_singular_values_s'][:]
                    projected=group['projected_singular_values_s'][:]
                    axis.semilogy(np.where(joint>0,joint,np.nan),color=f'C{i}',label=obs)
                    if mode=='joint':
                        axis.semilogy(np.where(projected>0,projected,np.nan),':',color=f'C{i}')
                axis.set(xlabel='Singular value index',ylabel='Scaled singular value (s)',
                         title=f'{n} events · {mode}')
        axes[0,0].legend(fontsize=8)
        fig.suptitle('Solid: joint / fixed design, dotted: after source projection')
        save(fig,root/'singular_spectra.png')
        f=archives[-1]
        images=[truth,*[f[f'joint/{obs}/bounded_damped/slowness_s_per_km'][:] for obs in OBS]]
        lower,upper=np.min(images),np.max(images)
        fig,axes=plt.subplots(1,5,figsize=(14,3.8),layout='constrained')
        for axis,label,image in zip(axes,('S_true',*OBS),images):
            im=axis.imshow(image.reshape(12,12).T,origin='lower',vmin=lower,vmax=upper,extent=(0,4.8,0,4.8))
            axis.set(title=label,xlabel='x (km)')
        axes[0].set_ylabel('z (km)')
        fig.colorbar(im,ax=axes,label='Slowness (s/km)',shrink=.75)
        fig.suptitle(f'{titles[-1]} events · joint · common scale')
        save(fig,root/'slowness_maps.png')
        fig,axes=plt.subplots(len(archives),4,figsize=(12,3*len(archives)),squeeze=False,layout='constrained')
        for row,(n,f) in enumerate(zip(titles,archives)):
            for j,obs in enumerate(OBS):
                axis=axes[row,j]
                d=np.diag(f[f'joint/{obs}/bounded_damped/svd/projected_effective_resolution'][:])
                im=axis.imshow(d.reshape(12,12).T,origin='lower',vmin=0,vmax=1)
                axis.set(title=f'{n} · {obs}',xticks=[],yticks=[])
        fig.colorbar(im,ax=axes,shrink=.6,label='Effective projected slowness resolution')
        save(fig,root/'resolution_maps.png')


def coverage_plot(root):
    with (root/'coverage.csv').open() as stream:
        data=[r for r in csv.DictReader(stream) if r['mode']=='joint' and r['observable']=='P']
    counts=[n for n in (5,29,100) if any(int(r['events'])==n for r in data)]
    if not counts:
        counts=sorted({int(r['events']) for r in data})
    fig,axes=plt.subplots(3,len(counts),figsize=(3.8*len(counts),8),squeeze=False,layout='constrained')
    for i,(key,label) in enumerate([('events_crossing','Events crossing'),
                                      ('length_km','Cumulative ray length (km)'),
                                      ('direction_diversity','Axial direction diversity')]):
        cap=1 if key=='direction_diversity' else max(float(r[key]) for r in data if int(r['events']) in counts)
        for j,n in enumerate(counts):
            values=np.array([float(r[key]) for r in data if int(r['events'])==n])
            axis=axes[i,j]
            im=axis.imshow(values.reshape(12,12).T,origin='lower',vmin=0,vmax=cap)
            axis.set(title=f'{n} events',xticks=[],yticks=[])
            if j==0:
                axis.set_ylabel(label)
        fig.colorbar(im,ax=axes[i],shrink=.65)
    save(fig,root/'coverage_maps.png')


def paired_and_starts(root,data):
    fields=('relative_slowness_error_percent','position_rms_m','acoustic_test_P_rmse_ms')
    primary={(r['events'],r['observable']): r for r in data if r['mode']=='joint' and r['variant']=='bounded_damped'}
    counts=sorted({int(key[0]) for key in primary})
    pairs=[]
    for n in counts:
        for a,b in combinations(OBS,2):
            left=primary[(str(n),a)]
            right=primary[(str(n),b)]
            pairs.extend(dict(events=n,observable_a=a,observable_b=b,metric=field,
                              difference_a_minus_b=float(left[field])-float(right[field]),
                              paired_draws=1) for field in fields)
    alternatives=[r for r in data if r['variant']=='bounded_alternate_start']
    start_rows=[]
    for row in alternatives:
        with h5py.File(root/f'n{int(row["events"]):03}'/'results.h5') as archive:
            groups=[archive[f'joint/{row["observable"]}/{name}'] for name in ('bounded_damped','bounded_alternate_start')]
            a,b=[g['slowness_s_per_km'][:] for g in groups]
            x,y=[g['estimated_sources_km'][:] for g in groups]
            start_rows.append(dict(events=row['events'],observable=row['observable'],
                                   training_rmse_abs_difference_ms=1000*abs(groups[0].attrs['training_rmse_s']-
                                                                            groups[1].attrs['training_rmse_s']),
                                   final_models_rms_difference_ms_per_km=1000*np.sqrt(np.mean((a-b)**2)),
                                   final_locations_rms_difference_m=1000*np.sqrt(np.mean(np.sum((x-y)**2,axis=1)))))
    for name,rows in [('paired_zero_radius',pairs),('multistart_comparison',start_rows)]:
        if rows:
            with (root/f'{name}.csv').open('w',newline='') as stream:
                writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)


def plots(root):
    data=prep(root)
    scaling_plot(data,root)
    maps_and_spectra(root)
    coverage_plot(root)
    paired_and_starts(root,data)
