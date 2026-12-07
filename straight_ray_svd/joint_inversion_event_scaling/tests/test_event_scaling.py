from tempfile import TemporaryDirectory

import h5py
import numpy as np

from earthgreen.eikonal_data import Geometry
from straight_ray_svd.joint_inversion_event_scaling.dataset import nested_positions
from straight_ray_svd.joint_inversion_event_scaling.forward import ray_tracer
from straight_ray_svd.joint_inversion_event_scaling.identifiability import diagnostics,theoretical_table
from straight_ray_svd.joint_inversion_event_scaling.inversion import Variant,spatial_operator,step_for_design
from straight_ray_svd.wave_kernel_inversion.jacobian_eikonal import first_arrival_field


def test_theoretical_threshold_and_projection(tmp_path):
    assert [r['maximum_projected_slowness_rank'] for r in theoretical_table([5,10,20,29,30,50,100])]==[25,50,100,144,144,144,144]
    slow=np.eye(2)
    src=slow[:,:1]
    with h5py.File(tmp_path/'checks.h5','w') as f:
        stats,_,_,_=diagnostics(np.c_[slow,src],slow,src,np.zeros((0,3)),Variant('base',.004,.005),
                                dict(relative_cutoff=.005,relative_thresholds=[1e-8],resolution_threshold=.25),f)
        assert stats['joint_rank']==2 and stats['joint_nullity']==1
        assert stats['source_rank']==1 and stats['projected_rank']==1
        np.testing.assert_allclose(f['scaled_slowness_projected_jacobian'][:],[[0,0],[0,1]])


def test_geometry_is_deterministic_nested_and_separate():
    initial=np.asarray([[1,1],[2,2],[3,3],[1,3],[3,1]])
    holdout=np.asarray([[2,1],[2,3]])
    settings=dict(geometry_seed=42,source_interior_margin_km=.6,domain_km=4.8,candidate_pool=500,
                  holdout_separation_km=.12,event_counts=[5,10,20,29,30,50,100])
    whole=nested_positions(initial,holdout,settings)
    np.testing.assert_array_equal(whole[:5],initial)
    np.testing.assert_array_equal(whole[:20],nested_positions(initial,holdout,settings|dict(event_counts=[20])))
    assert np.min(np.linalg.norm(whole[:,None]-holdout[None],axis=-1))>=.12
    assert len(np.unique(whole,axis=0))==100


def test_moments_preserve_midpoint_siddon_lengths():
    grid=Geometry((10,10,1),np.zeros(3),np.array([.4,.4,1.]),{}, {})
    dx=.05
    x,z=np.indices((81,81))*dx
    slow=.222*(1+.1*np.exp(-((x-2)**2+(z-2.1)**2)))
    receiver=np.array([.7,1.15])
    events=np.array([[3.,2.8],[.9,3.2],[1.2,.7],[2.1,3.1]])
    field,_=first_arrival_field(slow,dx,receiver)
    with TemporaryDirectory() as tmp:
        optimized,reference=ray_tracer(tmp)
        moments=optimized(field,dx,receiver,events,grid)
        np.testing.assert_allclose(moments[...,0],reference(field,dx,receiver,events,grid),atol=1e-10)
        assert np.all(np.hypot(moments[...,1],moments[...,2])<=moments[...,0]+1e-14)


def test_bounds_and_spatial_regularization_use_common_scaled_design():
    matrix=np.eye(5)
    lower,upper=np.full(5,-.2),np.full(5,.2)
    variant=Variant('smooth',.004,.005,.004,True)
    smoothing=variant.smoothing*spatial_operator((2,2),5)
    np.testing.assert_array_equal(smoothing[:,-1],0)
    np.testing.assert_allclose(smoothing@np.ones(5),0)
    step,_,strategy=step_for_design(matrix,np.arange(5.),lower,upper,variant,smoothing,np.zeros(5))
    assert strategy=='bounded_retained_svd'
    assert np.all(step>=lower-1e-12) and np.all(step<=upper+1e-12)
