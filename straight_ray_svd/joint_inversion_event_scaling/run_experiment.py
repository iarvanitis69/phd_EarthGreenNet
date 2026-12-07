"""Execute Phase A only, with a durable checkpoint for each event count."""
import argparse
import csv
from pathlib import Path
import resource
import tempfile
import time

import h5py
import numpy as np
import yaml

from ..heterogeneous_wave_experiment.wave import compile_solver
from ..joint_hypocenter_sensitivity.observations import OBS
from ..wave_kernel_inversion.svd_solver import contrasts
from .dataset import write_dataset
from .forward import ScalingModels,ray_tracer
from .identifiability import coverage,diagnostics,theoretical_table
from .inversion import Variant,fit,rms


def csv_rows(path,rows):
    if rows:
        with path.open('w',newline='') as stream:
            fields=list(dict.fromkeys(k for row in rows for k in row))
            writer=csv.DictWriter(stream,fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)


def scores(models,estimate,truth,fitted_sources,true_sources,dataset,mask):
    delta=estimate-truth
    pos=1000*(fitted_sources-true_sources)
    result=dict(relative_slowness_error_percent=100*np.linalg.norm(delta)/np.linalg.norm(truth),
                slowness_rmse_ms_per_km=1000*rms(delta),x_rmse_m=rms(pos[:,0]),z_rmse_m=rms(pos[:,1]),
                position_rms_m=float(np.sqrt(np.mean(np.sum(pos**2,axis=1)))),
                high_resolution_voxels=int(mask.sum()),
                high_resolution_slowness_rmse_ms_per_km=1000*rms(delta[mask]) if mask.any() else np.nan,
                high_resolution_relative_error_percent=(100*np.linalg.norm(delta[mask])/np.linalg.norm(truth[mask])
                                                        if mask.any() else np.nan))
    for split in ('validation','test'):
        group=dataset[split]
        points=group['sources_km'][:]
        target=contrasts(group['picks_s'][:,:,0])
        result[f'eikonal_{split}_P_rmse_ms']=1000*rms(contrasts(models.times(estimate,points))-target)
        try:
            result[f'acoustic_{split}_P_rmse_ms']=1000*rms(contrasts(models.predict('wave',estimate,points))-target)
            result[f'acoustic_{split}_status']='ok'
        except ValueError as exc:
            result[f'acoustic_{split}_P_rmse_ms']=np.nan
            result[f'acoustic_{split}_status']=str(exc)
    return result


def variants(settings,n,mode):
    damping,cutoff=settings['damping_s'],settings['relative_cutoff']
    base=[Variant('bounded_damped',damping,cutoff)]
    if mode=='joint' and n in settings['regularization_event_counts']:
        base.extend([Variant('undamped_pseudoinverse',0.,0.,bounded=False),
                     Variant('unbounded_damped',damping,cutoff,bounded=False),
                     Variant('bounded_smoothed',damping,cutoff,settings['spatial_smoothing_s']),
                     Variant('bounded_alternate_start',damping,cutoff,start_amplitude=settings['multistart_amplitude'])])
    return base


def run_count(root,models,dataset,settings,n):
    started=time.perf_counter()
    folder=root/f'n{n:03}'
    folder.mkdir(exist_ok=True)
    if (folder/'results.h5').exists():
        print(f'{n} events: checkpoint already complete',flush=True)
        return
    points=dataset['training/sources_km'][:n]
    picks=dataset['training/picks_s'][:n]
    truth=dataset['S_true_voxels_s_per_km'][:]
    wave_before=models.wave_count
    fields_before=models.fields
    benchmark_tables={k:[] for k in ('fits','iterations','rank_thresholds','coverage','coverage_correlations')}
    csv_rows(folder/'reference.csv',[dict(events=n,**scores(models,models.reference,truth,points,points,dataset,
                                                          np.zeros(len(truth),dtype=bool)))])
    with h5py.File(folder/'results.incomplete.h5','w') as archive:
        archive['true_sources_km']=points
        archive['observed_picks_s']=picks
        archive.attrs.update(events=n,equations=7*n,nominal_initial_radius_m=0,draw_count=1)
        for mode in ('joint','slowness'):
            for j,name in enumerate(OBS):
                for variant in variants(settings,n,mode):
                    group=archive.create_group(f'{mode}/{name}/{variant.name}')
                    model,source,design,slow,location,smoother,history,summary=fit(
                        models,points,picks[:,:,j],settings,mode,variant)
                    labels=dict(events=n,mode=mode,observable=name,variant=variant.name)
                    info,thresholds,diagonal,projected=diagnostics(design,slow,location,smoother,
                                                                  variant,settings,group.create_group('svd'))
                    result=scores(models,model,truth,source,points,dataset,projected>=settings['resolution_threshold'])
                    group['slowness_s_per_km']=model
                    group['estimated_sources_km']=source
                    group.attrs.update(summary|info|result)
                    benchmark_tables['fits'].append(labels|summary|info|result)
                    benchmark_tables['iterations'].extend(labels|step for step in history)
                    benchmark_tables['rank_thresholds'].extend(labels|row for row in thresholds)
                    if variant.name=='bounded_damped':
                        voxels,correlations=coverage(models.geometry_moments(model,source),model-truth,
                                                    diagonal,projected,settings['resolution_threshold'])
                        benchmark_tables['coverage'].extend(labels|row for row in voxels)
                        benchmark_tables['coverage_correlations'].extend(labels|row for row in correlations)
        for key,rows in benchmark_tables.items():
            csv_rows(folder/f'{key}.csv',rows)
        stats=dict(events=n,elapsed_s=time.perf_counter()-started,wave_solves=models.wave_count-wave_before,
                   eikonal_receiver_fields=models.fields-fields_before,
                   peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
                   cpu_gpu='CPU',variants=len(benchmark_tables['fits']))
        archive.attrs.update(stats)
        csv_rows(folder/'runtime.csv',[stats])
    (folder/'results.incomplete.h5').replace(folder/'results.h5')
    print(f'{n} events: {stats["variants"]} cases in {stats["elapsed_s"]:.1f} s',flush=True)


def aggregate(output):
    for name in ('fits','iterations','rank_thresholds','coverage','coverage_correlations','reference','runtime'):
        values=[]
        for folder in sorted(output.glob('n[0-9][0-9][0-9]')):
            if (folder/'results.h5').exists():
                with (folder/f'{name}.csv').open() as stream:
                    values.extend(csv.DictReader(stream))
        csv_rows(output/f'{name}.csv',values)
    from .visualization import plots
    plots(output)


def main():
    directory=Path(__file__).parent
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,default=directory/'config.yaml')
    parser.add_argument('--output',type=Path,default=directory/'results')
    parser.add_argument('--geometry',type=Path,default=directory.parent/'eikonal_envelope_experiment/results/results.h5')
    parser.add_argument('--validation',type=Path,default=directory.parent/'wave_kernel_inversion/results/results.h5')
    parser.add_argument('--counts',nargs='+',type=int)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    settings=yaml.safe_load(args.config.read_text())
    if settings['phase']!='A':
        parser.error('This entry point implements Phase A, at zero initial location perturbation.')
    counts=args.counts or settings['event_counts']
    if set(counts)-set(settings['event_counts']):
        parser.error('--counts must be a subset of configured event counts')
    with tempfile.TemporaryDirectory() as binary,h5py.File(args.geometry,'r') as prior, h5py.File(args.validation,'r') as earlier:
        physics=yaml.safe_load(prior.attrs['config_yaml'])
        inherited=yaml.safe_load((directory.parent/'joint_hypocenter_sensitivity/config.yaml').read_text())
        settings=physics|inherited|settings
        trace,_=ray_tracer(binary)
        models=ScalingModels(compile_solver(binary),physics,trace)
        models.stations=prior['stations_km'][:]
        models.threshold=prior['P_threshold'][:]
        models.reference=prior['reference_s_per_km'][:]
        path=args.output/'dataset.h5'
        if not path.exists():
            write_dataset(models,prior,earlier,settings,args.output)
        csv_rows(args.output/'theoretical_rank.csv',theoretical_table(settings['event_counts']))
        with h5py.File(path) as dataset:
            if dataset.attrs['geometry_seed']!=settings['geometry_seed'] or dataset.attrs['medium']!=settings['medium']:
                parser.error('existing dataset uses a different seed or medium; choose a new output directory')
            for n in counts:
                run_count(args.output,models,dataset,settings,n)
    aggregate(args.output)


if __name__=='__main__':
    main()
