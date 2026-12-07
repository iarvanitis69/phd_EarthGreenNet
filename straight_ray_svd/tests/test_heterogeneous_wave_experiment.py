import numpy as np

from straight_ray_svd.heterogeneous_wave_experiment.run import aggregate, positions, sensitivity
from straight_ray_svd.heterogeneous_wave_experiment.wave import V0, diagnose, random_slowness


def test_random_fields_are_repeatable_bounded_and_zero_mean():
    a = random_slowness(20, 100, 42)
    np.testing.assert_array_equal(a, random_slowness(20, 100, 42))
    assert not np.array_equal(a, random_slowness(20, 100, 43))
    np.testing.assert_allclose(a.mean(), 1/V0)
    np.testing.assert_allclose(np.max(abs(a*V0-1)), .20)
    np.testing.assert_allclose(random_slowness(0, 0, 42), 1/V0)


def test_same_draw_directions_and_requested_distances():
    radii = [50,100,200,500]
    draw = positions(42, radii)
    offsets = draw[:,1:]-draw[:,:1]
    expected = np.tile(radii, (len(draw),1))
    np.testing.assert_allclose(np.linalg.norm(offsets, axis=-1)*1000, expected)
    np.testing.assert_allclose(offsets/np.asarray(radii)[None,:,None],
                               np.broadcast_to(offsets[:,:1]/radii[0], offsets.shape))


def test_q_pair_removes_common_clock_and_pools_rms():
    p = np.zeros((1,2,8,7))
    delta = np.arange(8)*.001
    p[0,1,:,0] = delta + .1
    p[0,1,:,2] = .5*delta + .2
    labels = dict(percent=20, correlation_m=100, frequency_hz=5, seed=42)
    rows = sensitivity(p,[50],labels)
    assert rows[0]['q_envelope_peak'] > 1
    np.testing.assert_allclose(rows[1]['q_envelope_peak'], .5)
    np.testing.assert_allclose(aggregate(rows)[1]['q_envelope_peak_pooled'], .5)


def test_waveform_diagnostics_shift_with_identical_pulse():
    dt, hz = .0015, 5
    t = np.arange(1600)*dt
    x = (np.pi*hz*(t-.6))**2
    pulse = (1-2*x)*np.exp(-x)
    records = np.c_[pulse, np.roll(pulse, 40)]
    diagnostics = diagnose(records,dt,hz,1)
    np.testing.assert_allclose(diagnostics[1,:4]-diagnostics[0,:4], .06, atol=1e-6)
    np.testing.assert_allclose(diagnostics[1,4:], diagnostics[0,4:], atol=1e-6)
