import numpy as np

from straight_ray_svd.wave_kernel_inversion.forward_models import first_p
from straight_ray_svd.wave_kernel_inversion.iterative_inversion import line_search
from straight_ray_svd.wave_kernel_inversion.svd_solver import bounded_update, contrasts, factor, update
from straight_ray_svd.wave_kernel_inversion.uncertainty_analysis import candidate_draws


def test_independent_contrasts_and_common_event_time():
    data = np.arange(24.).reshape(3,8)
    np.testing.assert_allclose(contrasts(data),contrasts(data+np.array([[2],[13],[-5]])),atol=1e-14)
    projection = contrasts(np.eye(8)[None])
    np.testing.assert_allclose(projection@projection.T,np.eye(7),atol=1e-14)


def test_picking_interpolates_station_threshold():
    trace = np.array([[0,0],[1,2],[3,4]])
    np.testing.assert_allclose(first_p(trace,.1,np.array([2.,1.])),[.25,.15])


def test_svd_delta_and_bounded_update_are_separate():
    matrix = np.array([[2.,0,0],[0,1.,0]])
    residual = np.array([4.,1.])
    inversion,_ = factor(matrix)
    delta,fit = update(inversion,residual,.0,.0)
    np.testing.assert_allclose(delta,[2,1,0])
    assert fit['numerical_nullity']==1
    bounded = bounded_update(matrix,residual,np.ones(3),np.ones(3),.2,0.)
    np.testing.assert_allclose(bounded[:2],[.2,.2],atol=1e-10)
    assert bounded[2]==0


def test_candidates_are_exact_repeatable_and_unique():
    conf = dict(seed=42,mc_candidates_per_event=[3,4],mc_draws=10)
    sources = np.array([[1.,2.],[3.,3.]])
    points,indices,draws = candidate_draws(conf,sources,200)
    np.testing.assert_array_equal(draws,candidate_draws(conf,sources,200)[2])
    assert len(np.unique(indices,axis=0))==10
    assert np.max(np.linalg.norm(draws-sources,axis=-1))<=.2
    for event in range(len(points)):
        np.testing.assert_array_equal(draws[:,event],points[event][indices[:,event]])


def test_line_search_retries_using_nonlinear_prediction():
    class Model:
        def predict(self,forward,model,sources):
            return np.array([[model[0]**2,0.]])
    result = line_search(Model(),'wave',np.array([1.]),None,contrasts(np.array([[4.,0.]])),
                         np.array([2.]),[1.,.5],3/np.sqrt(2))
    np.testing.assert_allclose(result[0],[2.])
    assert result[2]==.5 and result[3][0][-1]=='no_decrease'
