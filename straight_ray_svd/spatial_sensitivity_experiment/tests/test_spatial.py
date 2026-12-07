import numpy as np

from straight_ray_svd.spatial_sensitivity_experiment.compute_kernels import Picking, geometry, difference, node_model
from straight_ray_svd.spatial_sensitivity_experiment.kernel_metrics import distances, metric
from straight_ray_svd.spatial_sensitivity_experiment.source_sensitivity import compare


def test_voxel_distances_and_signed_partial_metrics():
    grid = geometry(dict(domain_km=2., voxel_km=1.))
    d = distances(grid, np.array([.2,.25]), np.array([1.8,.25]))
    np.testing.assert_allclose(d, [0,.75,0,.75])
    r = metric(np.array([2.,-1.,np.nan,1.]),np.array([2.,0,4.,0.]),d,[100])
    assert r['voxels']==3 and r['F_100m']==.5 and r['negative_km']==-1
    assert r['positive_F_100m']==2/3 and r['negative_F_100m']==0


def test_whole_voxels_are_half_open():
    config = dict(domain_km=.8,voxel_km=.4)
    _, ids = node_model(config,'homogeneous',.1,geometry(config))
    np.testing.assert_array_equal(np.unique(ids, return_counts=True)[1], [16,20,20,25])
    assert ids[4,4]==3


def test_common_picking_window_recovers_subsample_shift():
    dt=.0015
    t=(np.arange(1600)+1)*dt
    def trace(shift):
        x=(np.pi*5*(t-.7-shift))**2
        return (1-2*x)*np.exp(-x)
    p=Picking(trace(0),dt,5,[2.5])
    moved, flags=p.measure_with_flags(trace(.0007))
    np.testing.assert_allclose(moved[0,:3]-p.baseline[0,:3],.0007,atol=.00002)
    assert not flags.any()


def test_difference_scales_with_reference_voxel():
    class Linear:
        grid=geometry(dict(domain_km=2.,voxel_km=1.))
        voxel_reference=np.array([.2,.3,.2,.3])
        def simulate(self, delta):
            return 2*delta@self.voxel_reference
    class Picks:
        def measure_with_flags(self, time):
            return np.array([[time]*4]), np.zeros((1,2),dtype=bool)
    k,*_=difference(Linear(),Picks(),1,.01)
    np.testing.assert_allclose(k,2.)


def test_shape_comparison_uses_common_support():
    grid=geometry(dict(domain_km=2.,voxel_km=1.))
    a=np.array([2.,3.,5.,np.nan])
    b=np.array([4.,6.,10.,20.])
    r=compare(a,b,grid,np.ones(4),np.ones(4))
    np.testing.assert_allclose([r['cosine'],r['relative_norm_change'],r['centroid_shift_km']], [1,1,0])
    assert r['common_voxels']==3


def test_boundary_voxel_does_not_perturb_padding(monkeypatch):
    from straight_ray_svd.spatial_sensitivity_experiment import compute_kernels as kernels

    class FakeAcoustic:
        def __init__(self, propagate, medium, frequency, *, dx, dt, stations, padding_nodes):
            padded = np.pad(medium, padding_nodes, mode='edge')
            self.courant = np.asarray((dt/dx/padded)**2,dtype=np.float32)
            self.time = self.pulse = np.arange(4)

        def simulate(self, source):
            return self.courant.reshape(-1,1)[:4], None, None

    monkeypatch.setattr(kernels,'Acoustic',FakeAcoustic)
    config=dict(domain_km=.8,voxel_km=.4,station_km=[.6,.6])
    forward=kernels.Forward(None,config,'homogeneous',5,[.3,.3],geometry(config),dx=.1,padding=.2)
    delta=np.zeros(4)
    delta[0]=.01
    np.testing.assert_array_equal(forward.simulate(delta),forward.simulate())
