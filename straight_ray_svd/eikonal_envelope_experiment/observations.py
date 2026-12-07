"""Waveform observables and oracle-Eikonal diagnostics."""
from itertools import combinations

import numpy as np

from ..spatial_sensitivity_experiment.compute_kernels import envelope, quadratic_peak
from ..wave_kernel_inversion.forward_models import first_p
from ..wave_kernel_inversion.svd_solver import contrasts

OBS = ('P', 'envelope', 'centroid')


def pick(traces, dt, threshold, frequency, config):
    p = first_p(traces,dt,threshold)
    time = (np.arange(len(traces))+1)*dt
    result = np.empty((traces.shape[1],len(OBS)))
    result[:,0] = p
    for station,t_p in enumerate(p):
        start = t_p-config['window_pre_cycles']/frequency
        stop = t_p+config['window_cycles']/frequency
        taper_start = stop+config['tail_gap_cycles']/frequency
        taper_end = taper_start+config['tail_taper_cycles']/frequency
        if start<time[0] or taper_end>time[-1]:
            raise ValueError('packet window or taper outside waveform record')
        window = (time>=start)&(time<stop)
        taper = .5*(1+np.cos(np.pi*np.clip((time-taper_start)/(taper_end-taper_start),0,1)))
        analytic = envelope(traces[:,station]*taper,dt)
        indices = np.flatnonzero(window)
        peak = int(indices[np.argmax(analytic[window])])
        peak = quadratic_peak(analytic,peak) if indices[0]<peak<indices[-1] else peak
        weight = analytic[window]**2
        if not weight.sum()>0:
            raise ValueError('empty packet energy')
        result[station,1:] = [(peak+1)*dt,(time[window]@weight)/weight.sum()]
    return result


def event_diagnostics(picks):
    rows = []
    for i,station_times in enumerate(picks):
        for j,name in enumerate(OBS[1:],1):
            values = station_times[:,j]-station_times[:,0]
            rows.append(dict(event=i,observable=name,mean_delay_s=values.mean(),
                             station_std_s=values.std(ddof=1),min_s=values.min(),max_s=values.max(),
                             range_s=np.ptp(values)))
    return rows


def metrics(predicted,observed):
    error = np.ravel(predicted-observed)
    corr = np.corrcoef(predicted.ravel(),observed.ravel())[0,1] if predicted.std() and observed.std() else np.nan
    return dict(n=len(error),rmse_s=np.sqrt(np.mean(error**2)),mae_s=np.mean(abs(error)),
                bias_s=error.mean(),correlation=corr)


def compare_oracle(predicted,picks):
    pairs = np.asarray(list(combinations(range(picks.shape[1]),2)))
    pair_eikonal = predicted[:,pairs[:,0]]-predicted[:,pairs[:,1]]
    pair_observed = picks[:,pairs[:,0],:]-picks[:,pairs[:,1],:]
    rows = []
    for i,name in enumerate(OBS):
        rows.extend([dict(observable=name,comparison='all_station_pairs',
                          **metrics(pair_eikonal,pair_observed[...,i])),
                     dict(observable=name,comparison='helmert',
                          **metrics(contrasts(predicted),contrasts(picks[...,i])))])
    return rows,pairs,pair_eikonal,pair_observed
