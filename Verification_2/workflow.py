"""Checkpointed station/noise cases, with twenty independent joint inversions."""
from __future__ import annotations

import json
from pathlib import Path
import time

import h5py
import numpy as np
from scipy.sparse import csr_matrix

from .data import load_known,load_truth
from .backend import Objective
from .optimizer import minimize_from,profile_point
from .diagnostics import metrics,rank_diagnostics,physical_jacobian

KNOWN=None
CONFIG=None
FOLDER=None
TRUTH=None
STARTS=None


def atomic_json(path:Path,value:dict)->None:
    temporary=path.with_suffix('.tmp.json');temporary.write_text(json.dumps(value,indent=2));temporary.replace(path)


def save_npz(path:Path,**arrays)->None:
    temporary=path.with_suffix('.tmp.npz')
    with temporary.open('wb') as stream:np.savez_compressed(stream,**arrays)
    temporary.replace(path)


def initialize(config:dict,folder:str,source:str)->None:
    """One read-only input object per worker; no optimizer state shared by jobs."""
    global KNOWN,CONFIG,FOLDER,TRUTH,STARTS
    CONFIG=config;FOLDER=Path(folder);KNOWN=load_known(Path(source));TRUTH=load_truth(Path(source))
    with h5py.File(FOLDER/'design.hd5','r') as handle:
        STARTS={n:handle[f'initial_latents/noise_{n:03d}_ms'][:] for n in config['noise_ms']}


def _read(path:Path)->dict:
    with np.load(path,allow_pickle=False) as record:
        return {key:record[key].copy() for key in record}


def process_case(case:dict,noise:int)->dict:
    """Original fields/bounds stay fixed; only masked observations enter SSE."""
    config=CONFIG;known=KNOWN;problem=known.problem(noise);mask=case['mask']
    folder=FOLDER/case['id']/f'noise_{noise:03d}_ms';folder.mkdir(parents=True,exist_ok=True)
    if (folder/'summary.json').exists():return json.loads((folder/'summary.json').read_text())
    start_clock=time.perf_counter();objective=Objective(problem,mask);starts=STARTS[noise]
    records=[];arrays=[];checkpoints=folder/'starts';checkpoints.mkdir(exist_ok=True)
    for i,initial in enumerate(starts):
        checkpoint=checkpoints/f'start_{i:03d}.npz'
        if checkpoint.exists():
            data=_read(checkpoint);info=json.loads(str(data['info_json']))
        else:
            params,h,event_losses,gradient,info=minimize_from(objective,initial,known.velocity_bounds,config['optimizer'])
            if not all(r.contains(q) for r,q in zip(problem.regions,h)):
                raise RuntimeError('A source escaped the unchanged Verification_1 bounds')
            result,predicted,errors,time_errors=metrics(h,params[-1],problem.observed,problem.stations,mask,TRUTH,problem.regions)
            rank,singular,scaled,_=rank_diagnostics(h,problem.stations,mask,params[-1],problem.regions,
                config['diagnostics']['practical_relative_singular_tolerance'])
            info.update(result);info.update(rank);info.update(start=i,noise_ms=noise,case=case['id'])
            data=dict(parameters=params,initial_parameters=initial,hypotheses=h,gradient=gradient,
                      predicted_arrivals=predicted,hypocenter_error_m=errors,origin_error_ms=time_errors,
                      singular_values=singular,scaled_singular_values=scaled,
                      info_json=np.asarray(json.dumps(info)))
            save_npz(checkpoint,**data)
            print('START_COMPLETED '+json.dumps({key:info[key] for key in
                ('case','noise_ms','start','velocity_km_s','slowness_s_km','total_loss_s2','arrival_rmse_ms',
                 'mean_hypocenter_error_m','origin_rmse_ms','numerical_rank','nullity','success','iterations','wall_s')}),flush=True)
        records.append(info);arrays.append(data)
    best_index=min(range(len(records)),key=lambda i:records[i]['solver_objective_sse_s2'])
    best=records[best_index];best_arrays=arrays[best_index]
    velocities=np.asarray([r['velocity_km_s'] for r in records])
    tolerance=max(config['diagnostics']['equivalent_relative_sse']*best['total_loss_s2'],
                  mask.sum()*(config['diagnostics']['equivalent_arrival_tolerance_ms']/1000)**2)
    equivalent=[r for r in records if r['total_loss_s2']<=best['total_loss_s2']+tolerance]
    summary=dict(case=case['id'],geometry=case['geometry'],station_count=case['station_count'],
                 noise_ms=noise,observations=int(mask.sum()),unknowns=401,starts=len(records),
                 best_start=best_index,best=best,velocity_mean_km_s=float(velocities.mean()),
                 velocity_std_km_s=float(velocities.std()),velocity_sample_std_km_s=float(velocities.std(ddof=1)),
                 velocity_min_km_s=float(velocities.min()),velocity_max_km_s=float(velocities.max()),
                 equivalent_starts=len(equivalent),equivalent_sse_tolerance_s2=float(tolerance),
                 equivalent_velocity_min_km_s=min(r['velocity_km_s'] for r in equivalent),
                 equivalent_velocity_max_km_s=max(r['velocity_km_s'] for r in equivalent),
                 converged_starts=sum(r['success'] for r in records),
                 numerical_rank_min=min(r['numerical_rank'] for r in records),
                 numerical_rank_max=max(r['numerical_rank'] for r in records),
                 inversion_wall_s=sum(r['wall_s'] for r in records),
                 mean_stations_per_event=float(mask.sum(axis=1).mean()),
                 station_aperture_km=case['available_station_aperture_km'])
    summary['structural_maximum_rank']=int(np.minimum(mask.sum(axis=1),4).sum()+int(np.any(mask.sum(axis=1)>4)))
    summary['structural_minimum_nullity']=401-summary['structural_maximum_rank']
    for key in ('velocity_error_percent','slowness_error_percent','mean_hypocenter_error_m','origin_rmse_ms','arrival_rmse_ms'):
        summary['all_starts_median_'+key]=float(np.median([r[key] for r in records]))
        summary['all_starts_mean_'+key]=float(np.mean([r[key] for r in records]))
    atomic_json(folder/'joint_summary.json',summary)
    profile_dir=folder/'profile';profile_dir.mkdir(exist_ok=True)
    profile_settings=dict(config['optimizer'],max_iterations=config['profile']['max_iterations'],
                          max_function_evaluations=config['profile']['max_function_evaluations'])
    # Uniform speed grid is defined solely by the existing [3,8] bounds.
    # The joint best is an additional OBSERVATION-derived point, not true V.
    velocities_grid=np.unique(np.r_[np.linspace(*known.velocity_bounds,config['profile']['points']),best['velocity_km_s']])
    profile_records=[];profile_arrays=[]
    for index,velocity in enumerate(velocities_grid):
        checkpoint=profile_dir/f'point_{index:03d}.npz'
        if checkpoint.exists():
            data=_read(checkpoint);info=json.loads(str(data['info_json']))
            if float(info['velocity_km_s'])!=float(velocity):raise ValueError('Profile checkpoint speed changed')
        else:
            seeds=[best_arrays['parameters']]+[starts[j] for j in range(config['profile']['starts_per_velocity']-1)]
            params,h,gradient,info=profile_point(problem,mask,float(velocity),seeds,known.velocity_bounds,profile_settings)
            # Post-fit truth errors do not affect profile selection, width or seeds.
            error,predicted,_,_=metrics(h,float(velocity),problem.observed,problem.stations,mask,TRUTH,problem.regions)
            info.update(error);info.update(velocity_km_s=float(velocity),point=index)
            data=dict(parameters=params,hypotheses=h,gradient=gradient,
                      info_json=np.asarray(json.dumps(info)))
            save_npz(checkpoint,**data)
            print('PROFILE_POINT '+json.dumps(dict(case=case['id'],noise_ms=noise,point=index,V=float(velocity),
                total_loss_s2=info['total_loss_s2'],success=info['success'],wall_s=info['wall_s'])),flush=True)
        profile_records.append(info);profile_arrays.append(data)
    profile_min=min(r['total_loss_s2'] for r in profile_records)
    equivalent_profile=[r for r in profile_records if r['total_loss_s2']<=profile_min+tolerance]
    summary.update(profile_points=len(profile_records),profile_minimum_sse_s2=profile_min,
                   sampled_equivalent_profile_min_velocity=min(r['velocity_km_s'] for r in equivalent_profile),
                   sampled_equivalent_profile_max_velocity=max(r['velocity_km_s'] for r in equivalent_profile),
                   profile_wall_s=sum(r['wall_s'] for r in profile_records),case_wall_s=time.perf_counter()-start_clock)
    temporary=folder/'solutions.tmp.hd5'
    with h5py.File(temporary,'w') as handle:
        handle.attrs.update(summary_json=json.dumps(summary),velocity_parameter_count=1,unknowns=401,
                            bounds_policy='original full-ten-station Verification_1 regions')
        handle.create_dataset('truth_hypotheses',data=TRUTH)
        handle.create_dataset('stations',data=problem.stations);handle.create_dataset('mask',data=mask)
        handle.create_dataset('observed_arrivals',data=problem.observed)
        for i,data in enumerate(arrays):
            group=handle.create_group(f'starts/{i:03d}');group.attrs['metrics_json']=str(data['info_json'])
            for key,value in data.items():
                if key!='info_json':group.create_dataset(key,data=value,compression='gzip')
        for i,data in enumerate(profile_arrays):
            group=handle.create_group(f'profile/{i:03d}');group.attrs['metrics_json']=str(data['info_json'])
            for key,value in data.items():
                if key!='info_json':group.create_dataset(key,data=value,compression='gzip')
        jac=physical_jacobian(best_arrays['hypotheses'],problem.stations,mask,best['velocity_km_s'])
        sparse=csr_matrix(jac);group=handle.create_group('best_physical_jacobian_csr')
        for key in ('data','indices','indptr'):group.create_dataset(key,data=getattr(sparse,key),compression='gzip')
        group.attrs['shape']=jac.shape
    temporary.replace(folder/'solutions.hd5')
    atomic_json(folder/'summary.json',summary)
    print('CASE_COMPLETED '+json.dumps({key:summary[key] for key in
        ('case','noise_ms','starts','converged_starts','velocity_mean_km_s','velocity_std_km_s',
         'velocity_min_km_s','velocity_max_km_s','equivalent_starts','inversion_wall_s','profile_wall_s')}),flush=True)
    return summary
