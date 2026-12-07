"""2-D pilot, joint relocation and a separate small 3-D solver benchmark."""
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
from .backtrack import compile_backtracker
from .forward import Models
from .identifiability import joint_diagnostics, source_diagnostics
from .inversion import joint_fit,score
from .loss_maps import maps
from .observations import OBS,delays,origin_check,pick,spatial_sensitivity

MEDIA = ('homogeneous','gaussian','layered','random')


def csv_file(path,rows):
    if rows:
        with path.open('w',newline='') as stream:
            fields=list(dict.fromkeys(key for row in rows for key in row))
            writer=csv.DictWriter(stream,fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)


def timings(models,start):
    return dict(elapsed_s=time.perf_counter()-start,wave_solves=models.wave_count,
                acoustic_seconds=models.wave_seconds,eikonal_receiver_fields=models.fields,
                bent_ray_event_sets=models.ray_sets,
                peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)


def audit(models,prior,settings,root):
    start=time.perf_counter()
    sources=prior['sources/training'][:]
    traces={name:prior[f'data/{name}/training/seismograms_pressure'][:] for name in MEDIA}
    tables={key:[] for key in ('origin_shift','source_picks','source_derivatives','source_identifiability',
                              'loss_maps','event_delays','station_delays','oracle_origin')}
    with h5py.File(root/'audit.incomplete.h5','w') as archive:
        archive.attrs['axes']='x,z (2-D)'
        archive['training_sources_km']=sources
        archive['stations_km']=models.stations
        for name in MEDIA:
            truth=prior[f'data/{name}/S_true_fine_s_per_km'][:]
            group=archive.create_group(name)
            group['S_true_fine']=truth
            group['S_true_voxels']=prior[f'inversion/{name}/S_true_voxels_s_per_km'][:]
            base=np.asarray([pick(trace,models) for trace in traces[name]])
            expected=prior[f'data/{name}/training/picks_s'][:]
            np.testing.assert_allclose(base[:,:,[0,2,3]],expected,atol=1e-12)
            group['training_picks_s']=base
            if name=='homogeneous':
                tables['origin_shift']=origin_check(models,truth,sources,settings)
                csv_file(root/'origin_shift.csv',tables['origin_shift'])
                print('Time-origin shift check complete',flush=True)
            selected,derivatives=spatial_sensitivity(models,truth,sources,base,traces[name],settings)
            tables['source_picks'].extend(dict(medium=name,**row) for row in selected)
            tables['source_derivatives'].extend(dict(medium=name,**row) for row in derivatives)
            wave={obs:np.empty((len(sources),len(models.stations),2)) for obs in OBS}
            for row in derivatives:
                if row['step_m']==50:
                    wave[row['observable']][row['event'],row['station'],('x','z').index(row['axis'])]=row['wave_s_per_km']
            geo=models.source_j(truth,sources,.05)
            diag=group.create_group('source_identifiability')
            diag['J_source_eikonal_s_per_km']=geo
            for key,field in wave.items():
                diag[f'J_source_{key}_s_per_km']=field
            data=source_diagnostics(wave|{'eikonal':geo},geo,settings,diag)
            tables['source_identifiability'].extend(dict(medium=name,**row) for row in data)
            data=maps(models,truth,sources,base,settings,group.create_group('loss_maps'))
            tables['loss_maps'].extend(dict(medium=name,**row) for row in data)
            detail,aggregate=delays(base,sources,models.stations)
            tables['event_delays'].extend(dict(medium=name,**row) for row in aggregate)
            tables['station_delays'].extend(dict(medium=name,**row) for row in detail)
            # Oracle, evaluated at the true source and truth. This is the only
            # branch that explicitly uses the known station-specific delay.
            geometric=models.times(truth,sources)
            known_delay=base-geometric[...,None]
            group['oracle_station_delay_s']=known_delay
            for j,observable in enumerate(OBS):
                artificial_t0=np.array([-.10,.05,0.,.10,-.05])
                absolute=base[...,j]+artificial_t0[:,None]
                solved=(absolute-geometric-known_delay[...,j]).mean(axis=1)
                profiled=(absolute-geometric).mean(axis=1)
                for e in range(len(sources)):
                    tables['oracle_origin'].append(dict(medium=name,observable=observable,event=e,
                        true_t0_s=artificial_t0[e],oracle_t0_s=solved[e],
                        profiled_t0_plus_delay_s=profiled[e],mean_known_delay_s=known_delay[e,:,j].mean()))
            archive.flush()
            for filename,rows in tables.items():
                csv_file(root/f'{filename}.csv',rows)
            print(f'{name}: waveform source derivatives and cost maps complete',flush=True)
        stats=timings(models,start)
        archive.attrs.update(stats)
        csv_file(root/'audit_runtime.csv',[stats])
    (root/'audit.incomplete.h5').replace(root/'audit.h5')


def common_starts(sources,settings):
    rng=np.random.default_rng(settings['seed']+1903)
    shape=(settings['draws'],len(sources))
    angle=rng.uniform(0,2*np.pi,shape)
    direction=np.stack((np.cos(angle),np.sin(angle)),axis=-1)*rng.random(shape)[...,None]**.5
    return {radius:sources[None]+direction*radius/1000 for radius in settings['radii_m']}


def fits(models,prior,settings,root,medium,mode_filter):
    start=time.perf_counter()
    folder=root/medium
    folder.mkdir(exist_ok=True)
    suffix='source' if mode_filter=='source' else 'full'
    final=folder/f'{suffix}.h5'
    if final.exists():
        raise FileExistsError(final)
    sources=prior['sources/training'][:]
    test_sources=prior['sources/test'][:]
    target=prior[f'data/{medium}/test/picks_s'][:,:,0]
    with h5py.File(root/'audit.h5') as archive:
        truth=archive[f'{medium}/S_true_fine'][:]
        voxels=archive[f'{medium}/S_true_voxels'][:]
        picks=archive[f'{medium}/training_picks_s'][:]
    draws=common_starts(sources,settings)
    rows,history,uncertainty,information=[],[],[],[]
    configurations=([('source',100,draws[100][:1])] if mode_filter=='source' else
                    [('slowness',0,sources[None])]+[('joint',r,d) for r,d in draws.items()])
    with h5py.File(folder/f'{suffix}.incomplete.h5','w') as archive:
        archive['true_sources_km']=sources
        archive['test_sources_km']=test_sources
        archive['observed_training_picks_s']=picks
        archive['test_P_s']=target
        archive['S_true_voxels']=voxels
        archive['S_ref']=models.reference
        for mode,radius,locations in configurations:
            key=f'{mode}_{radius}m'
            stage=archive.create_group(key)
            stage['initial_sources_km']=locations
            for j,observable in enumerate(OBS):
                fitted_models,fitted_sources,diagonals=[],[],[]
                obs=stage.create_group(observable)
                for draw,initial in enumerate(locations):
                    start_model=truth if mode=='source' else models.reference
                    model,estimated,stats,steps,blocks,diagonal=joint_fit(
                        models,start_model,initial,picks[:,:,j],settings,mode)
                    # Source-only keeps the exact fine truth for both the
                    # inversion and evaluation of held-out travel times.
                    score_here=score(models,model,estimated,voxels,sources,test_sources,target,
                                     acoustic=(mode!='joint' or draw==0))
                    tags=dict(medium=medium,mode=mode,radius_m=radius,draw=draw,observable=observable)
                    rows.append(tags|dict(initial_position_rms_m=1000*np.sqrt(np.mean(np.sum((initial-sources)**2,axis=1))),
                                          **stats)|score_here)
                    history.extend(tags|step for step in steps)
                    if draw==0:
                        information.append(tags|joint_diagnostics(*blocks,settings,obs.create_group('information')))
                    fitted_models.append(voxels if mode=='source' else model)
                    fitted_sources.append(estimated)
                    diagonals.append(diagonal)
                models_array=np.asarray(fitted_models)
                observed_std=models_array.std(axis=0,ddof=1) if len(locations)>1 else np.zeros(len(voxels))
                for field,value in dict(slowness_samples=models_array,mean_slowness=models_array.mean(axis=0),
                                        slowness_std=observed_std,slowness_bias=models_array.mean(axis=0)-voxels,
                                        source_samples_km=fitted_sources,resolution_diagonals=diagonals,
                                        mean_resolution_diagonal=np.mean(diagonals,axis=0)).items():
                    obs[field]=value
                ensemble=score(models,(truth if mode=='source' else models_array.mean(axis=0)),
                               np.mean(fitted_sources,axis=0),voxels,sources,test_sources,target)
                uncertainty.append(dict(medium=medium,mode=mode,radius_m=radius,observable=observable,
                                        draws=len(locations),rms_slowness_std_s_per_km=np.sqrt(np.mean(observed_std**2)),
                                        **{f'mean_model_{field}':v for field,v in ensemble.items()}))
            archive.flush()
            print(f'{medium}: {mode} at {radius} m, {len(locations)*4} fits complete',flush=True)
        stats=timings(models,start)
        archive.attrs.update(stats)
        # Some draw rows omit the deliberately uncomputed acoustic test.
        for row in rows:
            row.setdefault('acoustic_test_P_rmse_s',np.nan)
        for key,data in [('fits',rows),('history',history),('ensemble',uncertainty),('information',information),
                         ('runtime',[dict(medium=medium,mode=suffix,**stats)])]:
            csv_file(folder/f'{suffix}_{key}.csv',data)
    (folder/f'{suffix}.incomplete.h5').replace(final)


def oracle_relocation(models,prior,settings,root):
    """Known-delay, known-slowness source relocation with explicit t0 recovery."""
    sources=prior['sources/training'][:]
    initial=common_starts(sources,settings)[100][0]
    t0=np.array([-.10,.05,0.,.10,-.05])
    rows=[]
    with h5py.File(root/'audit.h5') as archive:
        for medium in MEDIA:
            group=archive[medium]
            truth=group['S_true_fine'][:]
            picks=group['training_picks_s'][:]
            delay=group['oracle_station_delay_s'][:]
            for j,name in enumerate(OBS):
                absolute=picks[:,:,j]+t0[:,None]
                # Profile t0 for each event by orthonormal contrasts.
                _,estimated,stats,_,_,_=joint_fit(models,truth,initial,absolute-delay[:,:,j],settings,'source')
                estimated_t0=(absolute-delay[:,:,j]-models.times(truth,estimated)).mean(axis=1)
                profiled=(absolute-models.times(truth,estimated)).mean(axis=1)
                location_error=1000*np.sqrt(np.mean(np.sum((estimated-sources)**2,axis=1)))
                rows.append(dict(medium=medium,observable=name,oracle_position_rms_m=location_error,
                                 oracle_t0_rmse_ms=1000*np.sqrt(np.mean((estimated_t0-t0)**2)),
                                 nuisance_t0_plus_delay_mean_s=profiled.mean(),**stats))
    csv_file(root/'oracle_relocation.csv',rows)


def nonlinear_tradeoff(models,settings,root):
    """Test compensation at fitted states without leaving the physical box."""
    from scipy.optimize import lsq_linear
    from ..wave_kernel_inversion.svd_solver import contrasts

    rows=[]
    scale=settings['slowness_scale_s_per_km']
    position_scale=settings['source_scale_km']
    bound=settings['relative_box']
    for medium in MEDIA:
        with h5py.File(root/medium/'full.h5') as archive:
            training=archive['observed_training_picks_s'][:]
            for j,name in enumerate(OBS):
                group=archive[f'joint_100m/{name}']
                model=group['slowness_samples'][0]
                source=group['source_samples_km'][0]
                shifted=source.copy()
                shifted[0,0]+=.01
                design=group['information/scaled_joint_J'][:]
                slow=design[:,:len(model)]
                delta=design[:,len(model)]*.01/position_scale
                equations=np.vstack((slow,1e-4*np.eye(len(model))))
                observations=np.r_[-delta,np.zeros(len(model))]
                lower=(models.reference*(1-bound)-model)/scale
                upper=(models.reference*(1+bound)-model)/scale
                result=lsq_linear(equations,observations,bounds=(lower,upper),tol=1e-10)
                if not result.success:
                    raise RuntimeError(f'tradeoff least squares: {result.message}')
                candidate=model+scale*result.x
                baseline=contrasts(models.times(model,source))
                shifted_prediction=contrasts(models.times(model,shifted))
                compensated=contrasts(models.times(candidate,shifted))
                observed=contrasts(training[:,:,j])
                rmse=lambda v: np.sqrt(np.mean(v*v))
                rows.append(dict(medium=medium,observable=name,source_x_shift_m=10.,
                                 baseline_training_rms_s=rmse(baseline-observed),
                                 shifted_training_rms_s=rmse(shifted_prediction-observed),
                                 compensated_training_rms_s=rmse(compensated-observed),
                                 uncompensated_time_change_rms_s=rmse(shifted_prediction-baseline),
                                 compensated_time_change_rms_s=rmse(compensated-baseline),
                                 rms_slowness_change_s_per_km=scale*rmse(result.x)))
    csv_file(root/'nonlinear_tradeoff.csv',rows)


def main():
    directory=Path(__file__).parent
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['audit','source','fit','plots','benchmark3d','oracle','tradeoff'])
    parser.add_argument('--medium',choices=MEDIA)
    parser.add_argument('--config',type=Path,default=directory/'config.yaml')
    parser.add_argument('--output',type=Path,default=directory/'results')
    parser.add_argument('--previous',type=Path,default=directory.parent/'eikonal_envelope_experiment/results/results.h5')
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    settings=yaml.safe_load(args.config.read_text())
    if args.stage=='plots':
        from .visualization import plots
        plots(args.output,settings)
    elif args.stage=='benchmark3d':
        from .benchmark_3d import benchmark
        csv_file(args.output/'benchmark_3d.csv',[benchmark()])
    else:
        with tempfile.TemporaryDirectory() as binary,h5py.File(args.previous,'r') as prior:
            configs=yaml.safe_load(prior.attrs['config_yaml'])
            model=Models(compile_solver(binary),configs,compile_backtracker(binary) if args.stage=='fit' else None)
            model.stations=prior['stations_km'][:]
            model.threshold=prior['P_threshold'][:]
            model.reference=prior['reference_s_per_km'][:]
            if args.stage=='audit':
                if (args.output/'audit.h5').exists():
                    parser.error('audit.h5 already exists. Choose a new --output.')
                audit(model,prior,settings,args.output)
            elif args.stage=='oracle':
                oracle_relocation(model,prior,settings,args.output)
            elif args.stage=='tradeoff':
                nonlinear_tradeoff(model,settings,args.output)
            else:
                if not args.medium:
                    parser.error('choose --medium for source or fit')
                fits(model,prior,settings,args.output,args.medium,args.stage)


if __name__=='__main__':
    main()
