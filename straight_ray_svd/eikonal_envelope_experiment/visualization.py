"""Oracle, held-out and uncertainty figures for the completed pilot."""
import csv
import gzip

import h5py
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from .observations import OBS


def rows(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def save(fig,path):
    fig.savefig(path,dpi=140,bbox_inches='tight')
    plt.close(fig)


def paired_comparisons(output):
    draw_lookup = {}
    for row in rows(output/'mc_draws.csv'):
        key = (row['medium'],int(row['radius_m']),int(row['draw']))
        draw_lookup.setdefault(key,{})[(row['method'],row['observable'])] = row
    summary_lookup = {(r['medium'],int(r['radius_m']),r['method'],r['observable']):r
                      for r in rows(output/'mc_summary.csv')}
    comparisons = [(('eikonal',obs),('eikonal','P')) for obs in OBS[1:]]
    comparisons += [(('eikonal',obs),('straight',obs)) for obs in OBS]
    groups = {}
    for (medium,radius,_),values in draw_lookup.items():
        groups.setdefault((medium,radius),[]).append(values)
    result = []
    for (medium,radius),draws in groups.items():
        for left,right in comparisons:
            a = summary_lookup[(medium,radius,*left)]
            b = summary_lookup[(medium,radius,*right)]
            delta = np.asarray([float(draw[left]['relative_error_percent'])-float(draw[right]['relative_error_percent'])
                                for draw in draws])
            test_delta = np.asarray([float(draw[left]['eikonal_test_P_rmse_s'])-
                                     float(draw[right]['eikonal_test_P_rmse_s']) for draw in draws])
            tol = 1e-10
            result.append(dict(medium=medium,radius_m=radius,method=left[0],observable=left[1],
                               comparator_method=right[0],comparator_observable=right[1],draws=len(draws),
                               lower_model_error_draws=int((delta < -tol).sum()),
                               mean_model_error_difference_percentage_points=delta.mean(),
                               mean_eikonal_test_difference_s=test_delta.mean(),
                               rms_voxel_std_difference_s_per_km=float(a['rms_voxel_std_s_per_km'])-
                                                                 float(b['rms_voxel_std_s_per_km']),
                               mean_model_acoustic_test_difference_s=float(a['mean_model_wave_test_P_rmse_s'])-
                                                                     float(b['mean_model_wave_test_P_rmse_s'])))
    with (output/'paired_comparisons.csv').open('w',newline='') as stream:
        writer = csv.DictWriter(stream,fieldnames=list(result[0]))
        writer.writeheader()
        writer.writerows(result)


def export_voxel_uncertainty(output):
    names = ('mean','std','relative_std','bias','p025','p975')
    with h5py.File(output/'results.h5') as archive, gzip.open(output/'voxel_uncertainty.csv.gz','wt',newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['medium','radius_m','method','observable','voxel_id','x_index','y_index',
                         'mean_s_per_km','std_s_per_km','relative_std','bias_s_per_km','p025_s_per_km','p975_s_per_km'])
        for medium,model in archive['inversion'].items():
            for radius,case in model.items():
                if not isinstance(case,h5py.Group):
                    continue
                for variant,summary in case['summary'].items():
                    method,observable = variant.split('_',1)
                    for i,values in enumerate(zip(*(summary[name][:] for name in names))):
                        writer.writerow([medium,int(radius.removesuffix('_m')),method,observable,i,i//12,i%12,*values])


def plots(output):
    oracle = [row for row in rows(output/'oracle.csv') if row['comparison']=='all_station_pairs']
    delays,nominal,reference,mc = [rows(output/f'{name}.csv') for name in
                                    ('event_delays','nominal','reference','mc_summary')]
    media = list(dict.fromkeys(r['medium'] for r in oracle))
    x = np.arange(len(media))
    fig,axes = plt.subplots(1,2,figsize=(11,4),layout='constrained')
    for j,observable in enumerate(OBS):
        values = [next(float(r['rmse_s'])*1000 for r in oracle if (r['medium'],r['observable'])==(m,observable))
                  for m in media]
        axes[0].bar(x+(j-1)*.23,values,width=.22,label=observable)
    for j,observable in enumerate(OBS[1:]):
        values = [[float(r['station_std_s'])*1000 for r in delays
                   if (r['medium'],r['observable'],r['split'])==(m,observable,'training')] for m in media]
        locations = x+(j-.5)*.24
        axes[1].boxplot(values,positions=locations,widths=.22,manage_ticks=False,patch_artist=True,
                        boxprops={'facecolor':f'C{j+1}','alpha':.55})
        axes[1].plot([],[],color=f'C{j+1}',label=observable)
    axes[0].set_ylabel('Oracle Eikonal pair RMSE (ms)')
    axes[1].set_ylabel('Within-event station delay SD (ms)')
    for axis in axes:
        axis.set_xticks(x,media,rotation=12)
        axis.legend()
    save(fig,output/'oracle_and_delays.png')
    fig,axes = plt.subplots(2,2,figsize=(11,7),layout='constrained')
    fields = ('relative_error_percent','wave_test_P_rmse_s','eikonal_test_P_rmse_s','training_final_rmse_s')
    labels = ('Slowness relative error (%)','Acoustic test P RMSE (ms)',
              'Eikonal test P RMSE (ms)','Native training RMSE (ms)')
    for axis,key,label in zip(axes.flat,fields,labels):
        for i,method in enumerate(('straight','eikonal')):
            for j,obs in enumerate(OBS):
                values = [next(float(r[key]) for r in nominal if (r['medium'],r['method'],r['observable'])
                               ==(m,method,obs)) for m in media]
                scale = 1000 if key.endswith('_s') else 1
                axis.plot(x,np.asarray(values)*scale,marker='o',color=f'C{j}',linestyle=['--','-'][i],
                          label=f'{method} {obs}')
        if key!='training_final_rmse_s':
            axis.plot(x,[float(r[key])*scale for r in reference],'k:',label='reference')
        axis.set_xticks(x,media,rotation=10)
        axis.set_ylabel(label)
    axes[0,0].legend(fontsize=7,ncol=2)
    save(fig,output/'nominal_comparison.png')
    for field,label,filename in (
        ('rms_voxel_std_s_per_km','RMS voxel standard deviation (ms/km)','hypocentre_uncertainty.png'),
        ('mean_draw_relative_error_percent','Mean relative slowness error (%)','hypocentre_model_error.png')):
        fig,axes = plt.subplots(2,2,figsize=(11,7),layout='constrained',sharex=True)
        for axis,medium in zip(axes.flat,media):
            for i,method in enumerate(('straight','eikonal')):
                for j,obs in enumerate(OBS):
                    subset = [r for r in mc if (r['medium'],r['method'],r['observable'])==(medium,method,obs)]
                    radii = [int(r['radius_m']) for r in subset]
                    values = [float(r[field])*(1000 if field.endswith('_km') else 1) for r in subset]
                    axis.plot(radii,values,marker='o',color=f'C{j}',linestyle=['--','-'][i],label=f'{method} {obs}')
            axis.set_title(medium)
            axis.set_xlabel('Hypocentre uncertainty radius (m)')
            axis.set_ylabel(label)
        axes[0,0].legend(fontsize=7,ncol=2)
        save(fig,output/filename)
    resolution_plots(output,media)
    paired_comparisons(output)
    export_voxel_uncertainty(output)


def resolution_plots(output,media):
    with h5py.File(output/'results.h5') as archive:
        fig,axes = plt.subplots(len(media),6,figsize=(13,2.1*len(media)),layout='constrained')
        for i,medium in enumerate(media):
            group = archive[f'inversion/{medium}/0_m/draw_0']
            for j,method in enumerate(('straight','eikonal')):
                for k,obs in enumerate(OBS):
                    axis = axes[i,3*j+k]
                    values = group[f'{method}_{obs}/final_resolution_diagonal'][:]
                    image = axis.imshow(values.reshape(12,12).T,origin='lower',vmin=0,vmax=1)
                    if i==0:
                        axis.set_title(f'{method}\n{obs}')
                    if j==0 and k==0:
                        axis.set_ylabel(medium)
                    axis.set(xticks=[],yticks=[])
        fig.colorbar(image,ax=axes,shrink=.6,label='Model resolution diagonal')
        save(fig,output/'resolution.png')
