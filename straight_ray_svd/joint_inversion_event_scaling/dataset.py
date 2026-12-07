"""Nested source catalog and shared acoustic observations for Phase A."""
import time

import h5py
import numpy as np

from ..joint_hypocenter_sensitivity.observations import OBS,pick


def nested_positions(initial,holdouts,settings):
    rng=np.random.default_rng(settings['geometry_seed'])
    margin=settings['source_interior_margin_km']
    pool=rng.uniform(margin,settings['domain_km']-margin,(settings['candidate_pool'],2))
    min_distance=np.min(np.linalg.norm(pool[:,None]-holdouts[None],axis=-1),axis=1)
    pool=pool[min_distance>=settings['holdout_separation_km']]
    distances=np.min(np.linalg.norm(pool[:,None]-initial[None],axis=-1),axis=1)
    sources=list(initial)
    for _ in range(max(settings['event_counts'])-len(initial)):
        index=np.argmax(distances)
        if distances[index]<=0:
            raise ValueError('candidate pool exhausted')
        point=pool[index]
        sources.append(point)
        distances=np.minimum(distances,np.linalg.norm(pool-point,axis=1))
    return np.asarray(sources)


def write_dataset(models,prior,earlier,settings,output):
    started=time.perf_counter()
    medium=settings['medium']
    fine=prior[f'data/{medium}/S_true_fine_s_per_km'][:]
    truth=prior[f'inversion/{medium}/S_true_voxels_s_per_km'][:]
    initial=prior['sources/training'][:]
    validation=earlier['sources/validation'][:]
    test=prior['sources/test'][:]
    sources=nested_positions(initial,np.concatenate((validation,test)),settings)
    old_trace=prior[f'data/{medium}/training/seismograms_pressure'][:]
    test_trace=prior[f'data/{medium}/test/seismograms_pressure'][:]
    if not np.array_equal(models.stations,prior['stations_km'][:]):
        raise ValueError('station geometry differs from prior training data')
    temp=output/'dataset.incomplete.h5'
    with h5py.File(temp,'w') as archive:
        archive['S_true_fine_s_per_km']=fine
        archive['S_true_voxels_s_per_km']=truth
        archive['S_ref_s_per_km']=models.reference
        archive['stations_km']=models.stations
        archive['P_threshold']=models.threshold
        archive['observable_names']=np.asarray(OBS,dtype=h5py.string_dtype())
        archive['event_counts']=settings['event_counts']
        for name,points,reused in [('training',sources,old_trace),('validation',validation,None),
                                   ('test',test,test_trace)]:
            group=archive.create_group(name)
            group['sources_km']=points
            reused_count=len(reused) if reused is not None else 0
            waveforms=np.asarray([reused[i] if i<reused_count else models.wave(fine,point)
                                  for i,point in enumerate(points)])
            picks=np.asarray([pick(trace,models) for trace in waveforms])
            if reused_count:
                np.testing.assert_array_equal(picks[:reused_count][:,:,[0,2,3]],
                                               prior[f'data/{medium}/{name}/picks_s'][:])
            group.create_dataset('seismograms_pressure',data=waveforms,compression='gzip',shuffle=True)
            group['picks_s']=picks
            group.attrs['reused_trace_count']=reused_count
        archive.attrs.update(medium=medium,geometry_seed=settings['geometry_seed'],
                             elapsed_s=time.perf_counter()-started,wave_solves=models.wave_count,
                             acoustic_seconds=models.wave_seconds,wave_dt_s=models.dt,wave_dx_km=models.dx,
                             wave_padding_km=models.padding,frequency_hz=models.config['frequency_hz'])
    temp.replace(output/'dataset.h5')
