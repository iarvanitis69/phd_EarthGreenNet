import numpy as np
from scipy import sparse
from scipy.signal import hilbert

from straight_ray_svd.nez_experiment import sweep
from straight_ray_svd.peak_extraction import station_peaks
from straight_ray_svd.source_sensitivity import timing_changes
from straight_ray_svd.svd_inversion import Inversion
from straight_ray_svd.synthetic_experiment import acoustic_traces


def test_vector_peaks_common_timestamp_and_earliest_observed_s(tmp_path):
    from obspy import Trace, UTCDateTime

    start = UTCDateTime('2026-01-01')
    # N starts one sample early. Its pre-overlap sample must not enter Hilbert.
    common = np.array([[0, 0, 0], [1, 3, 0], [6, 2, 2], [1, 1, 1],
                       [90, 90, 90], [0, 0, 0]], dtype=np.int32)
    channels = {}
    for i, name in enumerate(('HHN', 'HHE', 'HHZ')):
        samples = common[:, i]
        trace = Trace(np.r_[999, samples].astype(np.int32) if i == 0 else samples.copy())
        trace.stats.channel = name
        trace.stats.starttime = start-1 if i == 0 else start
        trace.stats.sampling_rate = 1.
        path = tmp_path/f'{name}.mseed'
        trace.write(str(path), format='MSEED')
        channels[name] = dict(path=path.name, s_arrival=dict(time=str(start+(4 if i==1 else 5)),
                                                          logic_checked=True))
    record = dict(station_p_arrival=dict(time=str(start+1), reliable=True), channels=channels)
    _, metrics = station_peaks(record, 'NEZ', tmp_path)
    assert metrics['s_channel'] == 'HHE'
    assert metrics['t_peak_amplitude'] == str(start+2)
    envelope = np.linalg.norm(hilbert(common.astype(float), axis=0), axis=1)[1:4]
    assert metrics['t_peak_envelope'] == str(start+1+int(envelope.argmax()))
    np.testing.assert_allclose(metrics['peak_envelope'], envelope.max())


def test_same_svd_for_all_lambdas_and_numeric_cutoff():
    matrix = sparse.csr_matrix([[2., 0, 0], [0, 1e-18, 0]])
    ref = np.ones(3)
    b = np.array([[3., 4., 5.], [1., 1., 1.]])
    solver = Inversion(matrix, ref, 8)
    delta, resolution, null, absolute_threshold, relative_threshold = sweep(solver, b, (0., 1.))
    assert absolute_threshold == 2*relative_threshold
    assert 1e-18 < absolute_threshold
    np.testing.assert_allclose(delta[:, 0], [[.5, 1, 1.5], [.4, .8, 1.2]])
    np.testing.assert_allclose(delta[:, 1], 0)
    np.testing.assert_allclose(resolution, [[1, 0], [.8, 0]])
    np.testing.assert_allclose(null, [0, 1])


def test_fractional_source_and_pair_shift():
    speed = np.full((31,31), 4.)
    stations = np.array([[10, 15], [20, 15]])
    first = acoustic_traces(speed, [15, 15], stations, .1, .008, 90)
    second = acoustic_traces(speed, [15.5, 15], stations, .1, .008, 90)
    np.testing.assert_allclose(first[:, 0], first[:, 1])
    assert not np.allclose(second[:, 0], second[:, 1])
    absolute, differential = timing_changes(np.array([[.2, .4], [.3, .5]]),
                                            np.array([[.3, .5], [.4, .7]]), np.array([[0, 1]]))
    np.testing.assert_allclose(absolute, [[.1, .1], [.1, .2]])
    np.testing.assert_allclose(differential, [[0, -.1]], atol=1e-15)
