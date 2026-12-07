"""Measure timing shifts directly from wavefields with the source moved."""
from itertools import combinations

import numpy as np
from scipy.signal import hilbert

from .peak_extraction import extrema
from .synthetic_experiment import acoustic_traces


def acoustic_picks(traces, dt):
    picks = []
    for trace, envelope in zip(traces.T, abs(hilbert(traces, axis=0)).T):
        maximum = np.max(abs(trace))
        if maximum <= 0:
            raise ValueError('synthetic_receiver_has_no_signal')
        p = np.flatnonzero(abs(trace) >= .02*maximum)[0]
        _, h, _, _ = extrema(trace, envelope, p, min(len(trace), p+100))
        picks.append((p*dt, h*dt))
    return picks


def timing_changes(baseline, moved, pairs):
    absolute = moved-baseline
    differential = absolute[..., pairs[:, 0], :]-absolute[..., pairs[:, 1], :]
    return absolute, differential


def synthetic_sensitivity(seed, group):
    # Reuse the original acoustic grid, time step, velocity and receivers.
    n, dx, dt = 101, .1, .008
    stations = np.array([[20, 20], [20, 50], [20, 80], [80, 20], [80, 50], [80, 80]])
    sources = np.random.default_rng(seed).integers(23, 78, (12, 2))[:6]
    pairs = np.asarray(list(combinations(range(len(stations)), 2)))
    angles = np.arange(8)*np.pi/4
    directions = np.c_[np.cos(angles), np.sin(angles)]
    x, y = np.indices((n, n))
    models = {
        'homogeneous': np.full((n, n), 4.5),
        'layered': np.where(y < 50, 4., 5.),
        'gaussian': 1/(1/4.5*(1+.18*np.exp(-((x-55)**2+(y-55)**2)/(2*13**2)))),
    }
    group['base_source_km'] = sources*dx
    group['station_km'] = stations*dx
    group['station_pairs'] = pairs
    group['unit_directions'] = directions
    group.attrs.update(dx_km=dx, dt_s=dt, trace_samples=330, peak_window_samples=100,
                       first_arrival_threshold_fraction=.02, observation_order='P, peak_envelope')
    rows = []
    for name, speed in models.items():
        medium = group.create_group(name)
        medium['true_slowness_s_per_km'] = 1/speed
        baseline = np.asarray([acoustic_picks(acoustic_traces(speed, src, stations, dx, dt, 330), dt)
                               for src in sources])
        medium['baseline_picks_s'] = baseline
        for radius in (50, 100, 200, 500):
            output = medium.create_group(f'{radius}_m')
            positions = sources[:, None, :] + directions[None, :, :]*radius/(1000*dx)
            moved = np.asarray([[acoustic_picks(acoustic_traces(speed, position, stations, dx, dt, 330), dt)
                                 for position in offsets] for offsets in positions])
            absolute, differential = timing_changes(baseline[:, None], moved, pairs)
            output['shifted_source_km'] = positions*dx
            output['picks_s'] = moved
            output['absolute_time_changes_s'] = absolute
            output['station_pair_time_changes_s'] = differential
            for kind, samples in [('absolute', absolute), ('station_pair', differential)]:
                rms = np.sqrt(np.mean(samples**2, axis=(0, 1, 2)))
                for i, method in enumerate(('P', 'peak_envelope')):
                    values = samples[..., i]
                    rows.append(dict(medium=name, radius_m=radius, timing=kind, method=method,
                                     rms_s=rms[i], median_abs_s=np.median(abs(values)),
                                     p95_abs_s=np.percentile(abs(values), 95),
                                     rms_s_per_km=rms[i]/(radius/1000), samples=values.size))
    return rows
