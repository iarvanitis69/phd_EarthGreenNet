"""Four picks in a shared packet window and source-shift diagnostics."""
import numpy as np
from scipy.signal import find_peaks

from ..eikonal_envelope_experiment.observations import pick as prior_pick
from ..spatial_sensitivity_experiment.compute_kernels import envelope,quadratic_peak
from ..wave_kernel_inversion.svd_solver import contrasts

OBS = ('P','amplitude','envelope','centroid')


def pick(trace,models,flags=False):
    dt,config = models.dt,models.config
    base = prior_pick(trace,dt,models.threshold,config['frequency_hz'],config)
    result = np.column_stack((base[:,0],np.zeros(len(base)),base[:,1:]))
    clock = dt*(np.arange(len(trace))+1)
    f = config['frequency_hz']
    details = []
    for i,p in enumerate(base[:,0]):
        ids = np.flatnonzero((clock>=p-config['window_pre_cycles']/f)&
                             (clock<p+config['window_cycles']/f))
        amplitude = abs(trace[:,i].astype(float))
        index = ids[np.argmax(amplitude[ids])]
        peak = quadratic_peak(amplitude,index) if ids[0]<index<ids[-1] else index
        result[i,1] = (peak+1)*dt
        if flags:
            start = p+(config['window_cycles']+config['tail_gap_cycles'])/f
            taper = .5*(1+np.cos(np.pi*np.clip((clock-start)/(config['tail_taper_cycles']/f),0,1)))
            env = envelope(trace[:,i]*taper,dt)
            peaks = ids[find_peaks(env[ids],prominence=.05*env[ids].max())[0]]
            delays = np.sort(np.r_[clock[peaks]-p,result[i,2]-p])
            delays = delays[np.r_[True,np.diff(delays)>2*dt]]
            details.append(delays)
    return (result,details) if flags else result


def spatial_sensitivity(models,truth,sources,baseline,traces,settings):
    rows,derivatives = [],[]
    steps = settings['source_steps_m']
    for e,source in enumerate(sources):
        _, branches = pick(traces[e],models,flags=True)
        for axis,label in enumerate(('x','z')):
            unit = np.eye(2)[axis]
            for h in steps:
                if h<50 and e!=0:
                    continue
                half = h/1000
                locations = (source-unit*half,source+unit*half)
                endpoints = [pick(models.wave(truth,position),models) for position in locations]
                wave_j = (endpoints[1]-endpoints[0])/(2*half)
                geo_j = np.diff(models.times(truth,np.asarray(locations)),axis=0)[0]/(2*half)
                for i,station in enumerate(models.stations):
                    reference_delay = baseline[e,i,2]-baseline[e,i,0]
                    anchors = branches[i]
                    selected = np.argmin(abs(anchors-reference_delay))
                    for sign,result,location in [(0,baseline[e],source),(-1,endpoints[0],locations[0]),
                                                 (1,endpoints[1],locations[1])]:
                        delay = result[i,2]-result[i,0]
                        switch = (abs(delay-reference_delay)>.25/models.config['frequency_hz']
                                  or np.argmin(abs(anchors-delay))!=selected)
                        rows.append(dict(event=e,station=i,axis=label,step_m=h,displacement_m=sign*h,
                                         source_x_km=location[0],source_z_km=location[1],
                                         envelope_branch_switch=bool(switch),
                                         **{f'{name}_s':result[i,j] for j,name in enumerate(OBS)}))
                    derivatives.extend(dict(event=e,station=i,axis=label,step_m=h,observable=name,
                                            wave_s_per_km=wave_j[i,j],eikonal_s_per_km=geo_j[i])
                                       for j,name in enumerate(OBS))
    return rows,derivatives


def origin_check(models,truth,sources,settings):
    rows = []
    for event,source in enumerate(sources):
        initial = pick(models.origin_wave(truth,source,0),models)
        for ms in settings['origin_shifts_ms']:
            shift = ms/1000
            moved = pick(models.origin_wave(truth,source,shift),models)+shift
            for j,name in enumerate(OBS):
                error = moved[:,j]-initial[:,j]-shift
                differential = contrasts(moved[None,:,j]-initial[None,:,j])
                rows.append(dict(event=event,shift_ms=ms,observable=name,
                                 median_derivative=float(np.median((moved[:,j]-initial[:,j])/shift)) if shift else np.nan,
                                 absolute_shift_error_s=np.max(abs(error)),
                                 differential_shift_error_s=np.max(abs(differential))))
    return rows


def delays(picks,sources,stations):
    rows,by_event = [],[]
    for e,source in enumerate(sources):
        distance = np.linalg.norm(stations-source,axis=1)
        for j,name in ((2,'envelope'),(3,'centroid')):
            measured = picks[e,:,j]-picks[e,:,0]
            slope = np.polyfit(distance,measured,1)[0]
            by_event.append(dict(event=e,observable=name,source_x_km=source[0],source_z_km=source[1],
                                 mean_s=measured.mean(),station_std_s=measured.std(ddof=1),
                                 slope_s_per_km=slope))
            rows.extend(dict(event=e,station=k,observable=name,source_x_km=source[0],source_z_km=source[1],
                             distance_km=distance[k],delay_s=measured[k]) for k in range(len(distance)))
    return rows,by_event
