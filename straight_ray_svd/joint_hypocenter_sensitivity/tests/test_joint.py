from pathlib import Path
from tempfile import TemporaryDirectory

import h5py
import numpy as np

from straight_ray_svd.heterogeneous_wave_experiment.wave import compile_solver
from straight_ray_svd.joint_hypocenter_sensitivity.forward import Models
from straight_ray_svd.joint_hypocenter_sensitivity.identifiability import joint_diagnostics,source_diagnostics
from straight_ray_svd.joint_hypocenter_sensitivity.inversion import step_for_box
from straight_ray_svd.joint_hypocenter_sensitivity.loss_maps import score_surface,summarize
from straight_ray_svd.joint_hypocenter_sensitivity.observations   import pick
from straight_ray_svd.wave_kernel_inversion.svd_solver import factor

SETTINGS=dict(relative_cutoff=.001,damping_s=.004,relative_box=.2,source_scale_km=.2,
              slowness_scale_s_per_km=.02,origin_scale_s=.04)


def test_t0_null_directions(tmp_path):
    j=np.array([[[1.,0.],[0.,1.],[-1.,0.],[0.,-1.]]])
    with h5py.File(tmp_path/'diag.h5','w') as archive:
        rows=source_diagnostics({'P':j},j,SETTINGS,archive)
        assert [x['numerical_rank'] for x in rows]==[3,2,3]
        p=archive['P/event_0/differential/numerical_null_projector'][:]
        np.testing.assert_allclose(p@np.array([0,0,1]),[0,0,1],atol=1e-14)
        p=archive['P/event_0/absolute_unknown_event_delay/numerical_null_projector'][:]
        np.testing.assert_allclose(p@np.array([0,0,1,-1]),[0,0,1,-1],atol=1e-12)


def test_projection_removes_source_shared_information(tmp_path):
    slow=np.eye(2)
    source=np.array([[1.],[0.]])
    joint=np.column_stack((slow,source))
    with h5py.File(tmp_path/'diag.h5','w') as archive:
        result=joint_diagnostics(joint,slow,source,SETTINGS,archive)
        assert result['slowness_rank_after_source_elimination']==1
        np.testing.assert_allclose(archive['undamped_data_projector'][:]+
                                   archive['numerical_null_space_projector'][:],np.eye(3))
        assert result['tradeoff_compensated_rms_s']<1e-12


def test_bounded_step_respects_physical_interval():
    a=np.eye(2)
    inv,_=factor(a)
    step,_,label=step_for_box(inv,a,np.array([4.,.1]),np.array([-.2,-.2]),np.array([.2,.2]),SETTINGS)
    assert label=='bounded_retained_SVD'
    assert np.all(abs(step)<=.2)


def test_map_minimum_is_invariant_to_event_clock():
    d=np.array([[0,1.,2.],[0.,2.,1.],[2.,1.,0.],[1.,2.,0.]])
    np.testing.assert_allclose(score_surface(d,d[0]+2.,2),score_surface(d,d[0],2),atol=1e-14)
    surface=np.asarray([[2.,1.,2.],[1.,0.,1.],[2.,1.,2.]])
    assert summarize(surface,np.array([-.025,0.,.025]),.025,.001)['location_error_m']==0


def test_actual_shifted_source_is_time_translation():
    config=dict(domain_km=2.,voxel_km=.4,stations_km=[[.56,.64],[1.6,1.52]],wave_dx_km=.04,
                wave_dt_s=.0025,padding_km=.4,wave_max_s=2.4,frequency_hz=5,
                window_cycles=2.5,window_pre_cycles=.25,tail_gap_cycles=.15,tail_taper_cycles=.65)
    with TemporaryDirectory() as tmp:
        model=Models(compile_solver(Path(tmp)),config)
        source=np.array([.88,1.04])
        original=model.origin_wave(model.reference,source,0)
        model.threshold=.01*abs(original).max(axis=0)
        baseline=pick(original,model)
        for offset in (-.2,.1):
            shifted=pick(model.origin_wave(model.reference,source,offset),model)+offset
            np.testing.assert_allclose(shifted-baseline,offset,atol=1e-12)


def test_native_backtracking_matches_python_midpoint():
    from earthgreen.eikonal_data import Geometry
    from straight_ray_svd.eikonal_envelope_experiment.ray_models import bent_rays
    from straight_ray_svd.joint_hypocenter_sensitivity.backtrack import compile_backtracker
    from straight_ray_svd.wave_kernel_inversion.jacobian_eikonal import first_arrival_field

    dx=.05
    x,z=np.indices((81,81))*dx
    medium=.222*(1+.1*np.exp(-((x-2)**2+(z-2.1)**2)))
    receiver=np.array([.7,1.15])
    events=np.array([[3.,2.8],[.9,3.2],[1.2,.7],[2.1,3.1]])
    grid=Geometry((10,10,1),np.zeros(3),np.array([.4,.4,1.]),{}, {})
    field,axis=first_arrival_field(medium,dx,receiver)
    with TemporaryDirectory() as tmp:
        native=compile_backtracker(tmp)
        np.testing.assert_allclose(native(field,dx,receiver,events,grid),
                                   bent_rays(field,axis,dx,receiver,events,grid),atol=1e-10)
