import numpy as np

from earthgreen.eikonal_data import Geometry
from straight_ray_svd.eikonal_envelope_experiment.inversion import filtered_bounded_step
from straight_ray_svd.eikonal_envelope_experiment.monte_carlo import paired_locations
from straight_ray_svd.eikonal_envelope_experiment.observations import compare_oracle,pick
from straight_ray_svd.eikonal_envelope_experiment.ray_models import bent_rays
from straight_ray_svd.wave_kernel_inversion.jacobian_eikonal import first_arrival_field,ray_matrix
from straight_ray_svd.wave_kernel_inversion.svd_solver import factor


def test_batched_eikonal_matches_prior_paths():
    dx=.05
    source=np.array([.7,1.15])
    stations=np.array([[3.,2.8],[.9,3.2],[1.2,.7],[2.1,3.1]])
    x,y=np.indices((81,81))*dx
    medium=.222*(1+.1*np.exp(-((x-2)**2+(y-2.1)**2)))
    grid=Geometry((10,10,1),np.zeros(3),np.array([.4,.4,1.]),{}, {})
    field,axis=first_arrival_field(medium,dx,source)
    np.testing.assert_allclose(bent_rays(field,axis,dx,source,stations,grid),
                               ray_matrix(field,axis,dx,source,stations,grid),atol=1e-10)


def test_picking_detects_known_waveform_delay_and_preserves_phase_relationship():
    dt=.0025
    t=dt*(np.arange(960)+1)
    x=(np.pi*5*(t-.65))**2
    pulse=(1-2*x)*np.exp(-x)
    traces=np.column_stack((pulse,np.roll(pulse,40)))
    configs=dict(window_cycles=2.5,window_pre_cycles=.25,tail_gap_cycles=.15,tail_taper_cycles=.65)
    picks=pick(traces,dt,np.full(2,.01),5,configs)
    np.testing.assert_allclose(picks[1]-picks[0],.1,atol=1e-7)
    assert (picks[:,1:] > picks[:,:1]).all()


def test_oracle_pair_errors_ignore_constant_event_delay():
    p=np.array([[1.,2.,3.],[.5,1.2,2.]])
    picks=np.stack((p,p+.1,p+np.array([[.2],[.4]])),axis=-1)
    rows,_,_,_=compare_oracle(p,picks)
    assert max(r['rmse_s'] for r in rows)<1e-14


def test_uniform_disk_draws_paired_across_radii():
    source=np.array([[1.,2.],[3.,1.]])
    config=dict(seed=42,draws_per_nonzero_radius=5,radii_m=[0,50,100])
    draws=paired_locations(source,config)
    np.testing.assert_array_equal(draws[0],source[None])
    np.testing.assert_allclose(draws[100]-source,2*(draws[50]-source),atol=1e-14)
    assert draws[50].shape==(5,2,2)
    assert np.max(np.linalg.norm(draws[50]-source,axis=-1))<=.05


def test_box_fallback_preserves_filter_and_feasible_when_unconstrained_step_crosses():
    matrix=np.diag([2.,.001])
    residual=np.array([4.,1.])
    reference=np.ones(2)
    inverter,_=factor(matrix)
    step,fit,kind=filtered_bounded_step(matrix,residual,reference,reference,.8*reference,1.2*reference,
                                      inverter,dict(damping_km=.1,relative_cutoff=.01,relative_box=.2))
    assert kind=='box_constrained_retained_svd'
    assert fit['effective_rank']==1
    np.testing.assert_allclose(step,[.2,0.],atol=1e-8)
