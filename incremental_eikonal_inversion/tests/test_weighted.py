"""Length conservation, weighted active votes, restart and full-state cycles."""
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import h5py
import numpy as np
from incremental_eikonal_inversion.state import ModelState,Ray
from incremental_eikonal_inversion.geometry import voxel_lengths
from incremental_eikonal_inversion.convergence import numeric_state,same_state
from incremental_eikonal_inversion.eikonal import Eikonal
from incremental_eikonal_inversion.engine import candidate,GeometryNotSettled
from incremental_eikonal_inversion.rays import extract
from incremental_eikonal_inversion.storage import save,load
from .helpers import problem


def ray(sid,value,lengths):
    return Ray('event',sid,value,np.array([[.1,.1,.2],[.2,.1,.2]]),dict(lengths),1.,0.)


class WeightedTests(unittest.TestCase):
    def setUp(self):
        self.c,self.g,self.e=problem()
        self.c['voxel_averaging']['mode']='path_length_weighted'
        self.s=ModelState(self.g,self.c)

    def test_given_900m_100m_example_and_single_ray(self):
        tx=self.s.transaction();tx.replace_ray(ray('S1',.4,{0:.9,1:.3}));tx.replace_ray(ray('S2',1.2,{0:.1}));tx.commit()
        self.assertAlmostEqual(self.s.a.flat[0],.48);self.assertAlmostEqual(self.s.a.flat[1],.4)
        self.assertEqual(self.s.N.flat[0],2);self.assertAlmostEqual(self.s.W.flat[0],1.)
        self.assertAlmostEqual(self.s.A.flat[0],.48);self.s.validate()

    def test_arithmetic_remains_available_with_same_ray_records(self):
        s=ModelState(self.g,mode='arithmetic');tx=s.transaction()
        tx.replace_ray(ray('S1',.4,{0:.9}));tx.replace_ray(ray('S2',1.2,{0:.1}));tx.commit()
        self.assertAlmostEqual(s.a.flat[0],.8);self.assertAlmostEqual(s.A.flat[0],1.6)
        self.assertAlmostEqual(s.W.flat[0],1.);s.validate()

    def test_retained_voxel_length_update_changes_mean_not_count(self):
        tx=self.s.transaction();tx.replace_ray(ray('S1',.4,{0:.9}));tx.replace_ray(ray('S2',1.2,{0:.1}));tx.commit()
        tx=self.s.transaction();tx.replace_ray(ray('S1',.4,{0:.1}))
        self.assertEqual(tx.length_changes['event','S1'][0],(.9,.1));tx.commit()
        self.assertEqual(self.s.N.flat[0],2);self.assertAlmostEqual(self.s.W.flat[0],.2)
        self.assertAlmostEqual(self.s.a.flat[0],.8);self.s.validate()

    def test_removal_last_ray_resets_all_aggregates_and_reference(self):
        tx=self.s.transaction();tx.replace_ray(ray('S1',.4,{0:.9}));tx.replace_ray(ray('S2',1.2,{0:.1}));tx.commit()
        tx=self.s.transaction();tx.replace_ray(ray('S1',.4,{}));tx.commit()
        self.assertAlmostEqual(self.s.a.flat[0],1.2);self.assertEqual(self.s.N.flat[0],1)
        tx=self.s.transaction();tx.replace_ray(ray('S2',1.2,{}));tx.commit()
        for key in ('N','W','A','a'):self.assertEqual(getattr(self.s,key).flat[0],0)
        self.assertAlmostEqual(self.s.slowness.flat[0],self.g.reference.flat[0]);self.s.validate()

    def test_tiny_real_intersection_is_not_discarded(self):
        tx=self.s.transaction();tx.replace_ray(ray('S1',.4,{0:1e-14}));tx.commit()
        self.assertEqual(self.s.N.flat[0],1);self.assertGreater(self.s.W.flat[0],0)
        self.assertAlmostEqual(self.s.a.flat[0],.4)

    def test_replacements_do_not_accumulate_roundoff_or_duplicate_votes(self):
        for i in range(100):
            tx=self.s.transaction();tx.replace_ray(ray('S1',(-1.)**i,{0:.001*(i+1)}));tx.commit()
        self.assertEqual(self.s.N.flat[0],1);self.assertAlmostEqual(self.s.W.flat[0],.1)
        self.s.validate()

    def test_sparse_trials_keep_lengths_and_sums_independent(self):
        first=self.s.transaction();second=self.s.transaction()
        first.replace_ray(ray('S1',.4,{0:.9}));second.replace_ray(ray('S1',1.2,{0:.1}))
        self.assertNotEqual(first.cell_lengths,second.cell_lengths)
        np.testing.assert_array_equal(self.s.W,0);np.testing.assert_array_equal(self.s.a,0)
        first.commit();self.assertAlmostEqual(self.s.a.flat[0],.4)
        with self.assertRaises(RuntimeError):second.commit()

    def test_checkpoint_roundtrip_keeps_weighted_sums_and_future_replacement(self):
        tx=self.s.transaction();tx.replace_ray(ray('S1',.4,{0:.9}));tx.replace_ray(ray('S2',1.2,{0:.1}));tx.commit()
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'state.hd5';save(p,self.s,self.c,dict(queue=['event']))
            with h5py.File(p,'r') as h:
                self.assertEqual(h.attrs['averaging_mode'],'path_length_weighted')
                self.assertIn('W',h['model']);self.assertIn('weighted_contributions',h['rays/0'])
            s,meta=load(p,self.g,self.c)
            for key in ('a','A','W','N'):np.testing.assert_array_equal(getattr(s,key),getattr(self.s,key))
            tx=s.transaction();tx.replace_ray(ray('S1',.4,{0:.1}));tx.commit()
            self.assertAlmostEqual(s.a.flat[0],.8);self.assertEqual(s.N.flat[0],2)
            c=deepcopy(self.c);c['voxel_averaging']['mode']='arithmetic'
            with self.assertRaisesRegex(ValueError,'averaging mode'):load(p,self.g,c)

    def test_polyline_length_exceeds_chord_and_is_conserved(self):
        points=np.array([[.1,.1,.2],[1.7,.1,.2],[1.7,2.1,.2],[.1,2.1,.2]])
        lengths=voxel_lengths(points,self.g,self.c['rays'])
        self.assertAlmostEqual(lengths.sum(),5.2)
        self.assertGreater(lengths.sum(),np.linalg.norm(points[-1]-points[0]))

    def test_axis_crossings_and_repeat_entry_are_summed(self):
        points=np.array([[.1,.1,.2],[1.1,.1,.2],[.1,.1,.2]])
        lengths=voxel_lengths(points,self.g)
        self.assertAlmostEqual(lengths[0,0,0],1.)
        self.assertAlmostEqual(lengths[1,0,0],1.)
        self.assertAlmostEqual(lengths.sum(),2.)

    def test_simultaneous_corner_crossings_anisotropic_grid_and_bounds(self):
        high=self.g.origin+np.asarray(self.g.shape)*self.g.spacing
        points=np.array([self.g.origin,high])
        self.assertAlmostEqual(voxel_lengths(points,self.g).sum(),np.linalg.norm(high))
        with self.assertRaises(ValueError):voxel_lengths(np.array([[-1.,0.,0.],high]),self.g)

    def test_same_membership_with_different_lengths_is_not_a_cycle(self):
        tx=self.s.transaction();r=ray('S1',.4,{0:.9});tx.replace_ray(r)
        a=numeric_state(tx,[r],[1.])
        b=numeric_state(tx,[replace(r,lengths={0:.8})],[1.])
        self.assertFalse(same_state(a,b,self.c['voxel_averaging']))
        b=numeric_state(tx,[r],[1.1]);self.assertFalse(same_state(a,b,self.c['voxel_averaging']))
        self.assertTrue(same_state(a,a,self.c['voxel_averaging']))

    def test_repeated_membership_with_changing_weights_runs_to_budget_not_false_cycle(self):
        c=deepcopy(self.c);c['processing']['max_geometry_passes']=4
        tx=self.s.transaction();tx.replace_ray(ray('old',.4,{0:1.}));tx.commit()
        # A controlled ray extractor changes L while retaining the same voxels.
        # This isolates cycle classification from geometric ray-tracing accuracy.
        counter=[0]
        def fake_extract(solver,field,event,h,params,*args):
            counter[0]+=1
            return [Ray(event.id,sid,params[sid],np.array([event.receivers[i],h.xyz]),
                         {0:1/(counter[0]+i+1)},1.,0.) for i,sid in enumerate(event.stations)]
        f=Eikonal(self.g,c['solver'])
        with patch('incremental_eikonal_inversion.engine.extract',fake_extract):
            with self.assertRaises(GeometryNotSettled) as caught:
                candidate(self.s,self.e,self.e.reference,dict(S1=1.2,S2=-.2),{self.e.id:self.e},f,c)
        self.assertEqual(caught.exception.diagnostics['convergence_state'],'iteration_budget_exhausted')
        self.assertEqual(caught.exception.diagnostics['geometry_passes'],4)
        self.assertEqual(self.s.N.flat[0],1)

    def test_ray_length_converges_as_tracing_step_is_reduced(self):
        f=Eikonal(self.g,self.c['solver']);field=f.solve(self.s,self.e.reference.xyz)
        totals=[]
        for step in (.4,.2,.1,.05,.025):
            settings=dict(self.c['rays'],step_fraction=step)
            rays=extract(f,field,self.e,self.e.reference,dict(S1=0.,S2=0.),settings,self.s)
            totals.append([sum(r.lengths.values()) for r in rays])
            for r in rays:self.assertAlmostEqual(sum(r.lengths.values()),np.linalg.norm(np.diff(r.path,axis=0),axis=1).sum())
        totals=np.asarray(totals)
        self.assertLess(np.linalg.norm(totals[-1]-totals[-2]),np.linalg.norm(totals[-1]-totals[0]))
        self.assertLess(np.max(abs(totals[-1]-totals[-2])/totals[-1]),.01)

if __name__=='__main__':unittest.main()
