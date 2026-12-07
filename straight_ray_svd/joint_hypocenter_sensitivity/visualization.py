"""Loss maps, waveform shifts, parameter tradeoffs and joint pilot summaries."""
import csv

import h5py
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from .identifiability import source_diagnostics
from .observations import OBS

MEDIA=('homogeneous','gaussian','layered','random')


def read(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def write(path,rows):
    if rows:
        with path.open('w',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
            writer.writeheader()
            writer.writerows(rows)


def save(fig,path):
    fig.savefig(path,dpi=130,bbox_inches='tight')
    plt.close(fig)


def loss_plots(root,archive):
    for medium in MEDIA:
        group=archive[f'{medium}/loss_maps']
        axis=1000*group['offset_km'][:]
        fields=[1000*group[k][:] for k in ('true','reference')]
        extent=(axis[0],axis[-1],axis[0],axis[-1])
        for j,name in enumerate(OBS):
            limit=max(f[:,j].max() for f in fields)
            fig,axes=plt.subplots(2,5,figsize=(13,5.9),layout='constrained',sharex=True,sharey=True)
            for k,field in enumerate(fields):
                for i,ax in enumerate(axes[k]):
                    loss=field[i,j]
                    im=ax.imshow(loss.T,origin='lower',extent=extent,vmin=0,vmax=limit)
                    a,b=np.unravel_index(loss.argmin(),loss.shape)
                    ax.scatter([0],[0],marker='*',c='white',s=30,edgecolors='k',linewidths=.5)
                    ax.scatter([axis[a]],[axis[b]],marker='x',c='tomato',s=20)
                    ax.contour(axis,axis,loss.T,levels=[loss.min()+1],colors='white',linewidths=.6)
                    if k==0:
                        ax.set_title(f'Event {i+1}')
                    if i==0:
                        ax.set_ylabel(('True','Reference')[k]+' · Δz (m)')
                    if k==1:
                        ax.set_xlabel('Δx (m)')
            fig.colorbar(im,ax=axes,shrink=.8,label='Profiled loss RMSE (ms)')
            fig.suptitle(f'{medium} · {name}')
            save(fig,root/f'loss_{medium}_{name}.png')


def source_plots(root):
    data=read(root/'source_picks.csv')
    fig,axes=plt.subplots(4,2,figsize=(10,11),layout='constrained')
    for row,medium in enumerate(MEDIA):
        for col,axis in enumerate(('x','z')):
            ax=axes[row,col]
            records=[r for r in data if (r['medium'],r['axis'],r['event'],r['station'])==(medium,axis,'0','0')]
            unique={float(r['displacement_m']):r for r in records}
            offsets=sorted(unique)
            for name in OBS:
                base=float(unique[0][f'{name}_s'])
                ax.plot(offsets,[1000*(float(unique[d][f'{name}_s'])-base) for d in offsets],'o-',label=name)
            ax.set_title(f'{medium} · {axis}')
            ax.set_xlabel(f'Δ{axis} (m)')
            ax.set_ylabel('Pick change (ms)')
    axes[0,0].legend(fontsize=8)
    save(fig,root/'source_pick_shifts.png')
    diagn=[r for r in read(root/'source_identifiability.csv') if r['mode']=='differential']
    fig,axes=plt.subplots(1,2,figsize=(10,4),layout='constrained')
    for name in (*OBS,'eikonal'):
        for ax,key in zip(axes,('x_rms_s_per_km','z_rms_s_per_km')):
            values=[np.mean([float(r[key]) for r in diagn if r['medium']==medium and r['observable']==name])
                    for medium in MEDIA]
            ax.plot(MEDIA,values,'o-',label=name)
            ax.tick_params(axis='x',rotation=10)
            ax.set_ylabel(key[0]+' sensitivity RMS (s/km)')
    axes[0].legend(fontsize=8)
    save(fig,root/'source_sensitivity.png')


def convergence_checks(root):
    data=read(root/'source_derivatives.csv')
    table=[]
    for medium in MEDIA:
        for name in OBS:
            for axis in ('x','z'):
                entries=[x for x in data if (x['medium'],x['observable'],x['axis'],x['event'])==(medium,name,axis,'0')]
                keyed={}
                for item in entries:
                    keyed.setdefault(float(item['step_m']),{})[int(item['station'])]=float(item['wave_s_per_km'])
                ref=np.asarray([keyed[12.5][i] for i in sorted(keyed[12.5])])
                for step,values in keyed.items():
                    cur=np.asarray([values[i] for i in sorted(values)])
                    table.append(dict(medium=medium,event=0,observable=name,axis=axis,step_m=step,
                                      rmse_vs_12_5m_s_per_km=np.sqrt(np.mean((cur-ref)**2))))
    write(root/'source_step_convergence.csv',table)


def add_eikonal_diagnostics(root,settings):
    original=read(root/'source_identifiability.csv')
    if any(row['observable']=='eikonal' for row in original):
        return
    with h5py.File(root/'audit.h5','r+') as archive:
        for medium in MEDIA:
            target=archive[f'{medium}/source_identifiability']
            if 'eikonal' in target:
                del target['eikonal']
            geo=target['J_source_eikonal_s_per_km'][:]
            original.extend(dict(medium=medium,**row) for row in source_diagnostics({'eikonal':geo},geo,settings,target))
    write(root/'source_identifiability.csv',original)


def joint_plots(root,fit,ensemble,history):
    joint=[r for r in fit if r['mode']=='joint']
    fig,axes=plt.subplots(2,2,figsize=(10,7),layout='constrained',sharex=True)
    for ax,medium in zip(axes.flat,MEDIA):
        for name in OBS:
            values=[]
            for radius in (50,100,200,500):
                subset=[float(r['position_rms_m']) for r in joint if
                        (r['medium'],r['observable'],int(r['radius_m']))==(medium,name,radius)]
                values.append(np.mean(subset))
            ax.plot((50,100,200,500),values,'o-',label=name)
        a=[np.mean([float(r['initial_position_rms_m']) for r in joint if
                    (r['medium'],r['observable'],int(r['radius_m']))==(medium,'P',radius)])
           for radius in (50,100,200,500)]
        ax.plot((50,100,200,500),a,'k:',label='initial')
        ax.set_title(medium)
        ax.set(xlabel='Initial uncertainty radius (m)',ylabel='Position RMS (m)')
    axes[0,0].legend(fontsize=8,ncol=2)
    save(fig,root/'relocation_errors.png')
    with h5py.File(root/'gaussian/full.h5') as archive:
        true=archive['true_sources_km'][:]
        ref=archive['S_true_voxels'][:]
        group=archive['joint_100m']
        initial=group['initial_sources_km'][0]
        fig,axes=plt.subplots(1,4,figsize=(13,3.8),layout='constrained')
        fields=[group[f'{name}/mean_slowness'][:] for name in OBS]
        low,high=np.min([*fields,ref]),np.max([*fields,ref])
        for ax,name,field in zip(axes,OBS,fields):
            im=ax.imshow(field.reshape(12,12).T,origin='lower',extent=(0,4.8,0,4.8),vmin=low,vmax=high)
            ax.scatter(*true.T,c='white',marker='*',edgecolors='black',s=45,label='true')
            ax.scatter(*initial.T,c='orange',marker='x',s=25,label='initial')
            ax.scatter(*group[f'{name}/source_samples_km'][0].T,c='cyan',edgecolors='black',s=20,label='fitted')
            ax.set_title(name)
            ax.set_xlabel('x (km)')
        axes[0].set_ylabel('z (km)')
        axes[0].legend(fontsize=7)
        fig.colorbar(im,ax=axes,shrink=.7,label='Mean slowness (s/km)')
        save(fig,root/'gaussian_models_and_sources.png')
        fig,axes=plt.subplots(2,4,figsize=(13,6),layout='constrained')
        corr=[group[f'{name}/information/estimator_correlation'][:144,144:] for name in OBS]
        for j,name in enumerate(OBS):
            for i,radius in enumerate((100,500)):
                sd=archive[f'joint_{radius}m/{name}/slowness_std'][:]
                if i==0:
                    cap=max(archive[f'joint_{r}m/{o}/slowness_std'][:].max() for r in (100,500) for o in OBS)
                im=axes[i,j].imshow(1000*sd.reshape(12,12).T,origin='lower',extent=(0,4.8,0,4.8),vmin=0,vmax=1000*cap)
                if i==0:
                    axes[i,j].set_title(name)
                if j==0:
                    axes[i,j].set_ylabel(f'{radius} m')
        fig.colorbar(im,ax=axes,shrink=.7,label='Slowness SD (ms/km)')
        save(fig,root/'gaussian_uncertainty.png')
        fig,axes=plt.subplots(1,4,figsize=(13,4),layout='constrained')
        for ax,name,values in zip(axes,OBS,corr):
            im=ax.imshow(values,aspect='auto',origin='lower',vmin=-1,vmax=1,cmap='RdBu_r')
            ax.set_title(name)
            ax.set_xlabel('Event parameter (x,z)')
        axes[0].set_ylabel('Voxel index')
        fig.colorbar(im,ax=axes,shrink=.7,label='Estimator correlation')
        save(fig,root/'slowness_source_correlation.png')
    fig,axes=plt.subplots(1,2,figsize=(10,4),layout='constrained')
    summary=[r for r in history if r['medium']=='gaussian' and r['mode']=='joint' and
             r['draw']=='0' and r['radius_m']=='100']
    for name in OBS:
        sub=[r for r in summary if r['observable']==name]
        axes[0].plot(range(len(sub)+1),[1000*float(sub[0]['loss_before_s'])]+[1000*float(r['loss_after_s']) for r in sub],
                     'o-',label=name)
    axes[0].set(xlabel='Iteration',ylabel='Training RMSE (ms)')
    for name in OBS:
        r=[v for v in ensemble if v['medium']=='gaussian' and v['mode']=='joint' and v['observable']==name]
        axes[1].plot([int(v['radius_m']) for v in r],[1000*float(v['rms_slowness_std_s_per_km']) for v in r],
                     'o-',label=name)
    axes[1].set(xlabel='Initial uncertainty radius (m)',ylabel='RMS slowness SD (ms/km)')
    axes[0].legend(fontsize=8)
    save(fig,root/'joint_convergence_and_uncertainty.png')


def delay_plots(root):
    data=read(root/'station_delays.csv')
    fig,axes=plt.subplots(2,2,figsize=(10,7),layout='constrained',sharex=True)
    for ax,medium in zip(axes.flat,MEDIA):
        for name in ('envelope','centroid'):
            selected=[r for r in data if (r['medium'],r['observable'])==(medium,name)]
            ax.scatter([float(r['distance_km']) for r in selected],
                       [1000*float(r['delay_s']) for r in selected],s=13,alpha=.7,label=name)
        ax.set_title(medium)
        ax.set(xlabel='Source–station distance (km)',ylabel='Delay from P (ms)')
    axes[0,0].legend(fontsize=8)
    save(fig,root/'delays_by_distance.png')
    data=read(root/'source_derivatives.csv')
    by_case={}
    for row in data:
        key=tuple(row[x] for x in ('medium','event','station','axis','step_m'))
        by_case.setdefault(key,{})[row['observable']]=row
    output=[]
    for (medium,event,station,axis,step),group in by_case.items():
        p=float(group['P']['wave_s_per_km'])
        for name in ('envelope','centroid'):
            output.append(dict(medium=medium,event=event,station=station,axis=axis,step_m=step,observable=name,
                               delay_derivative_s_per_km=float(group[name]['wave_s_per_km'])-p))
    write(root/'delay_source_derivatives.csv',output)


def plots(root,settings):
    add_eikonal_diagnostics(root,settings)
    convergence_checks(root)
    delay_plots(root)
    with h5py.File(root/'audit.h5') as archive:
        loss_plots(root,archive)
    source_plots(root)
    tables={key:[] for key in ('fits','history','ensemble','information','runtime')}
    for medium in MEDIA:
        for mode in ('source','full'):
            for key,table in tables.items():
                table.extend(read(root/medium/f'{mode}_{key}.csv'))
    for key,rows in tables.items():
        write(root/f'pilot_{key}.csv',rows)
    joint_plots(root,tables['fits'],tables['ensemble'],tables['history'])
