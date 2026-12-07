"""Read existing arrival picks and complete missing P–S extrema in a sidecar."""
from contextlib import ExitStack, contextmanager
from pathlib import Path
import time

import h5py
import numpy as np
from scipy.signal import hilbert

from earthgreen.eikonal_data import _cart, _json, _number

from .build_sparse_matrix import Event


def extrema(samples, envelope, start, stop):
    """Return sample indices and values for |A| and |Hilbert analytic signal|."""
    if not 0 <= start < stop <= len(samples):
        raise ValueError('invalid_p_s_sample_window')
    amplitude = np.abs(samples[start:stop])
    section = envelope[start:stop]
    if not np.isfinite(amplitude).all() or not np.isfinite(section).all():
        raise ValueError('nonfinite_waveform')
    i, j = np.argmax(amplitude), np.argmax(section)
    return start+i, start+j, float(amplitude[i]), float(section[j])


def station_peaks(record, component, waveforms):
    from obspy import UTCDateTime, read

    def checked_pick(pick, flag, error):
        if not isinstance(pick, dict) or pick.get(flag) is not True or not pick.get('time'):
            raise ValueError(error)
        return UTCDateTime(pick['time'])

    p = checked_pick(record.get('station_p_arrival'), 'reliable', 'missing_reliable_p')
    if component == 'NEZ':
        return vector_peaks(record.get('channels', {}), p, waveforms)
    channel = record.get('channels', {}).get(component)
    if not channel:
        raise ValueError('missing_component')
    s = checked_pick(channel.get('s_arrival'), 'logic_checked',
                     channel.get('s_arrival_reason') or 'missing_observed_s')
    if s <= p:
        raise ValueError('s_not_after_p')
    keys = ('p_s_peak_amplitude_time_utc', 'p_s_peak_time_utc',
            'p_s_peak_amplitude', 'p_s_peak_envelope')
    if all(channel.get(key) is not None for key in keys):
        a, h = (UTCDateTime(channel[key]) for key in keys[:2])
        peak_a, peak_h = (_number(channel[key]) for key in keys[2:])
        provenance = 'archive'
    else:
        if not waveforms or not channel.get('path'):
            raise ValueError('missing_peak_fields_and_waveform_path')
        stream = read(str(Path(waveforms).expanduser() / channel['path'])).select(channel=component)
        if len(stream) != 1 or np.ma.is_masked(stream[0].data):
            raise ValueError('expected_one_continuous_trace')
        trace = stream[0]
        if p < trace.stats.starttime or s > trace.stats.endtime:
            raise ValueError('p_s_outside_trace')
        fs, start = trace.stats.sampling_rate, trace.stats.starttime
        first, stop = (int(np.ceil((pick-start)*fs-1e-6)) for pick in (p, s))
        data = np.asarray(trace.data, dtype=float)
        i, j, peak_a, peak_h = extrema(data, abs(hilbert(data)), first, stop)
        a, h = start+i/fs, start+j/fs
        saved = channel.get('p_s_peak_time_utc')
        # Native boundaries publishes the same envelope on the full trace.
        if saved and channel.get('p_arrival', {}).get('time') == str(p):
            if abs(UTCDateTime(saved)-h) > .51/fs:
                raise ValueError('archived_envelope_disagrees_with_waveform')
            h = UTCDateTime(saved)
        provenance = 'waveform'
    if not (p <= a < s and p <= h < s and np.isfinite([peak_a, peak_h]).all()
            and min(peak_a, peak_h) >= 0):
        raise ValueError('invalid_p_s_peak')
    return (p, a, h), dict(t_P=str(p), t_S=str(s), t_peak_amplitude=str(a),
                           t_peak_envelope=str(h), envelope_minus_P_s=h-p,
                           peak_amplitude=peak_a, peak_envelope=peak_h,
                           component=component, provenance=provenance)


def vector_peaks(channels, p, waveforms):
    """Vector amplitude and analytic-component norm on a common sample grid."""
    from obspy import UTCDateTime, read

    if not waveforms:
        raise ValueError('missing_waveform_root')
    traces, arrivals, paths = [], {}, {}
    for component in ('HHN', 'HHE', 'HHZ'):
        record = channels.get(component, {})
        if not record.get('path'):
            raise ValueError(f'missing_waveform_path:{component}')
        path = Path(waveforms).expanduser()/record['path']
        stream = read(str(path)).select(channel=component)
        if len(stream) != 1 or np.ma.is_masked(stream[0].data):
            raise ValueError(f'expected_one_continuous_trace:{component}')
        traces.append(stream[0])
        paths[component] = str(path)
        pick = record.get('s_arrival')
        if isinstance(pick, dict) and pick.get('logic_checked') is True and pick.get('time'):
            time = UTCDateTime(pick['time'])
            if time > p:
                arrivals[component] = time
    if not arrivals:
        raise ValueError('missing_observed_s_NEZ')
    s_channel = min(arrivals, key=arrivals.get)
    s = arrivals[s_channel]
    fs = float(traces[0].stats.sampling_rate)
    if fs <= 0 or any(not np.isclose(t.stats.sampling_rate, fs, rtol=0, atol=1e-8) for t in traces):
        raise ValueError('NEZ_sampling_rates_do_not_match')
    start = max(t.stats.starttime for t in traces)
    offsets = np.asarray([(start-t.stats.starttime)*fs for t in traces])
    indices = np.rint(offsets).astype(int)
    if np.any(abs(offsets-indices) > 1e-4):
        raise ValueError('NEZ_sample_grids_do_not_align')
    count = min(len(t.data)-i for t, i in zip(traces, indices))
    if count < 3 or p < start or s > start+(count-1)/fs:
        raise ValueError('p_s_outside_common_NEZ_trace')
    data = np.column_stack([np.asarray(t.data[i:i+count], dtype=float) for t, i in zip(traces, indices)])
    if not np.isfinite(data).all():
        raise ValueError('nonfinite_NEZ_waveforms')
    amplitude = np.linalg.norm(data, axis=1)
    envelope = np.linalg.norm(hilbert(data, axis=0), axis=1)
    first, stop = (int(np.ceil((pick-start)*fs-1e-6)) for pick in (p, s))
    i, j, peak_a, peak_h = extrema(amplitude, envelope, first, stop)
    a, h = start+i/fs, start+j/fs
    return (p, a, h), dict(t_P=str(p), t_S=str(s), t_peak_amplitude=str(a),
                           t_peak_envelope=str(h), envelope_minus_P_s=h-p,
                           peak_amplitude=peak_a, peak_envelope=peak_h, component='NEZ',
                           s_channel=s_channel, sample_rate_hz=fs, common_start_utc=str(start),
                           **{f'{ch}_path': paths[ch] for ch in paths},
                           **{f'{ch}_S_utc': str(arrivals[ch]) if ch in arrivals else '' for ch in paths})


@contextmanager
def read_archive(path, wait_s):
    deadline = time.monotonic() + wait_s
    while True:
        try:
            archive = h5py.File(Path(path).expanduser(), 'r')
        except BlockingIOError:
            if time.monotonic() >= deadline:
                raise
            time.sleep(.15)
            continue
        if '__storage__/transaction' not in archive:
            break
        archive.close()
        if time.monotonic() >= deadline:
            raise RuntimeError(f'{path}: archive has a pending transaction')
        time.sleep(.15)
    with archive:
        yield archive


def pilot_events(config, grid):
    """Read a seeded, bounded sample of events and record every screened station."""
    accepted, rejected, events = [], [], []
    mode = 'boundaries_only'
    with ExitStack() as stack:
        boundary = stack.enter_context(read_archive(config['boundaries'], config['archive_wait_s']))
        root = boundary['collections/boundaries/events/included']
        verified = None
        if config.get('verification'):
            verification = stack.enter_context(read_archive(config['verification'], config['archive_wait_s']))
            verified = verification['collections/verification/events/included']
            mode = 'verification_included'
        elif not config.get('allow_boundaries_only'):
            raise ValueError('verification.hd5 required unless allow_boundaries_only is enabled')
        eligible = sorted(root.keys() if verified is None else root.keys() & verified.keys())
        names = np.random.default_rng(config['seed']).permutation(eligible)
        for event in names[:config['pilot_scan_limit']]:
            group = root[event]
            try:
                source = grid.validate_point(_cart(boundary, event), 'source')
            except (ValueError, KeyError) as error:
                rejected.append(dict(event=event, station='', reason=str(error)))
                continue
            stations, points, times, records = [], [], [], []
            for name in sorted(group):
                if name == 'event.json' or not name.endswith('.json'):
                    continue
                station = name[:-5]
                try:
                    document = _json(group[name])
                    record = document['data']['included']
                    qc = document.get('status', 'included')
                    if qc != 'included':
                        raise ValueError('boundaries_station_excluded')
                    if verified is not None:
                        if name not in verified[event] or 'included' not in _json(verified[event][name])['data']:
                            raise ValueError('verification_station_excluded')
                    point = grid.validate_point(_cart(boundary, event, station), 'station')
                    if np.array_equal(point, source):
                        raise ValueError('zero_length_ray')
                    picks, metrics = station_peaks(record, config['component'], config.get('waveforms'))
                except (KeyError, ValueError, OSError, TypeError) as error:
                    rejected.append(dict(event=event, station=station, reason=str(error)))
                    continue
                stations.append(station)
                points.append(point)
                times.append(picks)
                records.append(dict(event=event, station=station, qc=qc, qc_source=mode, **metrics))
            if len(stations) < 2:
                rejected.extend(dict(event=event, station=station, reason='fewer_than_two_usable_stations')
                                for station in stations)
                rejected.append(dict(event=event, station='', reason='fewer_than_two_usable_stations'))
                continue
            zero = times[0][0]
            events.append(Event(event, source, stations, np.asarray(points),
                                np.asarray([[pick-zero for pick in row] for row in times])))
            accepted.extend(records)
            if len(events) == config['pilot_events']:
                break
    return events, accepted, rejected
