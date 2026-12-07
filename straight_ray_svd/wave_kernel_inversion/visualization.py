"""Standalone pilot convergence, spectrum, model, resolution and MC figures."""
import csv

import h5py
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from .iterative_inversion import METHODS
from .resolution_analysis import errors


def csv_rows(path, rows):
    if rows:
        with path.open('w',newline='') as stream:
            writer = csv.DictWriter(stream,fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def save(fig,path):
    fig.savefig(path,dpi=150,bbox_inches='tight')
    plt.close(fig)


def history_plots(archive,root):
    truth = archive['truth/gaussian/voxels_s_per_km'][:]
    fig,axes = plt.subplots(1,2,figsize=(10,4),layout='constrained')
    for method in METHODS:
        results = archive[f'gaussian_5/{method}']
        iterations = [results[name] for name in sorted(results) if name.startswith('iteration_')]
        steps = [iterations[0].attrs['loss_before_s']]+[iteration.attrs['loss_after_s'] for iteration in iterations]
        states = [iterations[0]['input_model'][:]]+[iteration['output_model'][:] for iteration in iterations]
        axes[0].plot(np.arange(len(steps)),1000*np.asarray(steps),'o-',label=method)
        axes[1].plot(np.arange(len(states)),[100*np.linalg.norm(state-truth)/np.linalg.norm(truth)
                                            for state in states],'o-',label=method)
    axes[0].set(xlabel='Iteration',ylabel='Native forward train RMSE (ms)')
    axes[1].set(xlabel='Iteration',ylabel='Relative slowness error (%)')
    axes[0].legend()
    save(fig,root/'convergence.png')
    fig,axes = plt.subplots(1,2,figsize=(10,4),layout='constrained')
    for axis,case in zip(axes,('homogeneous_2','gaussian_5')):
        for method in METHODS:
            singular = archive[f'{case}/{method}/iteration_0/singular_values_km'][:]
            axis.semilogy(np.arange(1,len(singular)+1),singular,'o-',label=method)
        axis.set(xlabel='Singular value index',ylabel='Singular value (km)',title=case.replace('_',' '))
    axes[0].legend()
    save(fig,root/'singular_values.png')


def model_plots(archive,root,config):
    case = archive['gaussian_5']
    ref,truth = archive['S_ref_s_per_km'][:],archive['truth/gaussian/voxels_s_per_km'][:]
    n = round(config['domain_km']/config['voxel_km'])
    extent = (0,config['domain_km'],0,config['domain_km'])
    models = [ref,truth,*[case[f'{method}/model'][:] for method in METHODS]]
    low,high = np.min(models),np.max(models)
    fig,axes = plt.subplots(1,5,figsize=(14,3.8),layout='constrained',sharex=True,sharey=True)
    for axis,values,title in zip(axes,models,('Reference','Truth',*METHODS)):
        im = axis.imshow(values.reshape(n,n).T,origin='lower',extent=extent,vmin=low,vmax=high)
        axis.set_title(title)
        axis.set_xlabel('x (km)')
    axes[0].set_ylabel('y (km)')
    fig.colorbar(im,ax=axes,label='Slowness (s/km)',shrink=.75)
    save(fig,root/'slowness_models.png')
    fig,axes = plt.subplots(1,3,figsize=(10,3.8),layout='constrained',sharex=True,sharey=True)
    for axis,method in zip(axes,METHODS):
        group = case[method]
        key = max(name for name in group if name.startswith('iteration_'))
        resolution = group[f'{key}/resolution_diagonal'][:]
        im = axis.imshow(resolution.reshape(n,n).T,origin='lower',extent=extent,vmin=0,vmax=1)
        axis.set_title(method)
        axis.set_xlabel('x (km)')
    axes[0].set_ylabel('y (km)')
    fig.colorbar(im,ax=axes,label='Resolution diagonal',shrink=.75)
    save(fig,root/'resolution_maps.png')


def event_count_plot(archive,root):
    truth = archive['truth/gaussian/voxels_s_per_km'][:]
    mask = np.ones_like(truth,dtype=bool)
    rows = []
    fig,ax = plt.subplots(figsize=(6,4),layout='constrained')
    for method in METHODS:
        values = []
        for n in (2,5):
            model = archive[f'gaussian_{n}/{method}/iteration_0/output_model'][:]
            result = errors(model,truth,mask)
            rows.append(dict(method=method,events=n,iterations=1,**result))
            values.append(result['relative_error_percent'])
        ax.plot([2,5],values,'o-',label=method)
    ref = archive['S_ref_s_per_km'][:]
    ax.axhline(errors(ref,truth,mask)['relative_error_percent'],color='.4',linestyle='--',label='Reference')
    ax.set(xlabel='Training events',ylabel='Relative slowness error (%)',xticks=[2,5])
    ax.legend()
    csv_rows(root/'event_count_accuracy.csv',rows)
    save(fig,root/'event_count_accuracy.png')


def reuse_model_check(archive,root):
    path = archive['gaussian_5/wave']
    if 'iteration_1' not in path:
        return
    before,after = path['iteration_0/weighted_A'][:],path['iteration_1/weighted_A'][:]
    old_model,new_model = path['iteration_0/input_model'][:],path['iteration_1/input_model'][:]
    csv_rows(root/'reuse_model_check.csv',[dict(
        relative_model_change=np.linalg.norm(new_model-old_model)/np.linalg.norm(old_model),
        relative_jacobian_change=np.linalg.norm(after-before)/np.linalg.norm(after),
        reused_approximate_jacobian=False)])


def mc_plot(root,config):
    radii = [r for r in config['radii_m'] if (root/f'mc_{r}_m/results.h5').exists()]
    if not radii:
        return
    rows,reuse,fields=[],[],[]
    for radius in radii:
        path = root/f'mc_{radius}_m'
        with (path/'draw_errors.csv').open() as stream:
            draw_errors = list(csv.DictReader(stream))
        with (path/'uncertainty_summary.csv').open() as stream:
            for row in csv.DictReader(stream):
                draws = [r for r in draw_errors if r['method']==row['method']]
                relative = np.asarray([float(r['relative_error_percent']) for r in draws])
                rows.append(row | dict(mean_draw_relative_error_percent=relative.mean(),
                                       std_draw_relative_error_percent=relative.std(ddof=1),
                                       accepted_draws=sum(float(r['beta'])>0 for r in draws)))
        with (path/'reuse_check.csv').open() as stream:
            reuse.extend(csv.DictReader(stream))
        with h5py.File(path/'results.h5') as archive:
            fields.append([archive[f'summary_{m}/std'][:] for m in METHODS])
    csv_rows(root/'uncertainty_summary.csv',rows)
    csv_rows(root/'reuse_source_check.csv',reuse)
    n = round(config['domain_km']/config['voxel_km'])
    cap = np.max(fields)*1000
    fig,axes = plt.subplots(len(radii),3,figsize=(9,2.4*len(radii)),squeeze=False,layout='constrained')
    for i,(radius,group) in enumerate(zip(radii,fields)):
        for j,(method,field) in enumerate(zip(METHODS,group)):
            axis = axes[i,j]
            im = axis.imshow(1000*field.reshape(n,n).T,origin='lower',vmin=0,vmax=cap)
            axis.set(xticks=[],yticks=[])
            if i==0:
                axis.set_title(method)
            if j==0:
                axis.set_ylabel(f'{radius} m')
    fig.colorbar(im,ax=axes,label='Slowness standard deviation (ms/km)',shrink=.65)
    save(fig,root/'uncertainty_maps.png')


def plot_results(root,config):
    with h5py.File(root/'results.h5') as archive:
        history_plots(archive,root)
        model_plots(archive,root,config)
        event_count_plot(archive,root)
        reuse_model_check(archive,root)
    mc_plot(root,config)
