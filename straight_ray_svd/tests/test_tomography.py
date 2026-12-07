import numpy as np
from scipy.linalg import helmert

from earthgreen.eikonal_data import Geometry
from straight_ray_svd.build_sparse_matrix import Event, assemble
from straight_ray_svd.peak_extraction import extrema, station_peaks
from straight_ray_svd.straight_ray_tracing import voxel_lengths
from straight_ray_svd.svd_inversion import Inversion
from straight_ray_svd.synthetic_experiment import mathematical
from straight_ray_svd.validation import split_events


def cube():
    return Geometry((2, 2, 2), np.zeros(3), np.ones(3), {}, {})


def test_diagonal_and_clipped_parallel_ray():
    grid = cube()
    ids, lengths = voxel_lengths([-1, -1, -1], [3, 3, 3], grid)
    np.testing.assert_array_equal(ids, [0, 7])
    np.testing.assert_allclose(lengths, np.sqrt(3))
    ids, lengths = voxel_lengths([-1, .5, 2], [3, .5, 2], grid)
    np.testing.assert_array_equal(ids, [1, 5])
    np.testing.assert_allclose(lengths, 1)
    assert not len(voxel_lengths([-1, .5, 3], [3, .5, 3], grid)[0])


def test_common_event_time_removed_and_covariance_whitened():
    stations = np.array([[1.5, .2, .2], [.2, 1.5, .2], [.2, .2, 1.5]])
    times = np.arange(9).reshape(3, 3)
    event = Event('event', np.array([.2]*3), ['a', 'b', 'c'], stations, times+12345)
    rays, matrix, b = assemble([event], cube())
    h = helmert(3)
    np.testing.assert_allclose(h @ h.T, np.eye(2), atol=1e-14)
    np.testing.assert_allclose(matrix.toarray(), h @ rays.toarray(), atol=1e-14)
    np.testing.assert_allclose(b, h @ times, atol=1e-10)


def test_bounded_inversion_and_null_space():
    from scipy.sparse import csr_matrix
    matrix = csr_matrix([[1., 0, 0], [0, 2., 0]])
    solver = Inversion(matrix, np.ones(3), 8)
    b = np.array([[2.], [2.]])
    solution = solver.estimate(b, 0, 0, .1)
    np.testing.assert_allclose(solution['model'][:, 0], [2, 1, 1])
    np.testing.assert_allclose(solution['null_space_diagonal'], [0, 0, 1])
    np.testing.assert_allclose(solution['timing_std'][:, 0], [.1, .05, 0])
    np.testing.assert_allclose(solver.bounded(b, 0)[:, 0], [1.2, 1, 1])


def test_extrema_use_distinct_series_and_exclude_s():
    assert extrema(np.array([99, -4, 2, 99]), np.array([99, 5, 6, 99]), 1, 3) == (1, 2, 4, 6)


def test_archive_peaks_and_missing_s():
    import pytest
    p, a, h, s = [f'2026-01-01T00:00:0{i}.000000Z' for i in range(4)]
    component = dict(s_arrival=dict(time=s, logic_checked=True),
                     p_s_peak_amplitude_time_utc=a, p_s_peak_time_utc=h,
                     p_s_peak_amplitude=1., p_s_peak_envelope=2.)
    record = dict(station_p_arrival=dict(time=p, reliable=True), channels={'HHZ': component})
    _, metrics = station_peaks(record, 'HHZ', None)
    assert metrics['envelope_minus_P_s'] == 2
    component['s_arrival'] = 'NOT_AVAILABLE'
    with pytest.raises(ValueError, match='missing_observed_s'):
        station_peaks(record, 'HHZ', None)


def test_event_split_and_projection():
    events = list(range(15))
    train, val, test = split_events(events, 42)
    assert (len(train), len(val), len(test)) == (9, 3, 3)
    assert sorted(train+val+test) == events
    result = mathematical(42, 8)
    assert result['rank'] + result['nullity'] == result['unknowns']
    assert result['nullity'] > 0


def test_monte_carlo_replays_seed_and_zero_radius(tmp_path):
    import h5py
    from straight_ray_svd.uncertainty_analysis import monte_carlo

    grid = cube()
    event = Event('event', np.array([.5]*3), ['a', 'b'],
                  np.array([[1.5, .2, .2], [.2, 1.5, .2]]),
                  np.array([[.2, .22, .23], [.3, .31, .32]]))
    config = dict(realizations=3, seed=4, radii_m=[0, 500], max_dense_mib=8)
    parameters = [(0., .3)]*3
    with h5py.File(tmp_path/'replay.h5', 'w') as archive:
        for name in ('first', 'second'):
            monte_carlo([event], grid, np.full(8, .2), parameters, config, archive.create_group(name))
        fixed = archive['first/0_m/models'][:]
        np.testing.assert_array_equal(fixed, np.broadcast_to(fixed[0], fixed.shape))
        first = archive['first/500_m']
        second = archive['second/500_m']
        np.testing.assert_array_equal(first['sources_km'][:], second['sources_km'][:])
        np.testing.assert_array_equal(first['models'][:], second['models'][:])
        assert np.all(np.linalg.norm(first['sources_km'][:]-event.source, axis=-1) <= .5)
