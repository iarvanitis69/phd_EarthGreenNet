"""One raw snapshot, unclipped means, history-limited support and solver agreement."""
from copy import deepcopy
from pathlib import Path
import tempfile
import unittest
import numpy as np
from incremental_eikonal_inversion.state import ModelState,Ray
from incremental_eikonal_inversion.smoothing import neighbor_table,snapshot
from incremental_eikonal_inversion.storage import save,load
from incremental_eikonal_inversion.eikonal import Eikonal
from .helpers import problem


def observation(sid,value,cells):
    return Ray('event',sid,value,np.array([[.1,.1,.2],[.2,.1,.2]]),{int(c):.1 for c in cells},1.,0.)


class SmoothingTests(unittest.TestCase):
    def setUp(self):
        self.c,self.g,self.e=problem()
        self.c['spatial_smoothing'].update(enabled=True,**{'lambda':.5})
        self.s=ModelState(self.g,self.c)
        self.center=int(np.ravel_multi_index((2,2,1),self.g.shape))
        self.other=int(np.ravel_multi_index((3,2,1),self.g.shape))

    def test_six_neighbors_and_no_boundary_wrapping(self):
        table=neighbor_table(self.g.shape)
        self.assertEqual(np.count_nonzero(table[self.center]>=0),6)
        self.assertEqual(np.count_nonzero(table[0]>=0),3)
        coords=np.array(np.unravel_index(table[self.center],self.g.shape)).T
        np.testing.assert_array_equal(np.abs(coords-[2,2,1]).sum(axis=1),1)

    def test_single_snapshot_formula_and_no_smoothed_neighbor_feedback(self):
        tx=self.s.transaction();tx.replace_ray(observation('A',.8,[self.center]));tx.replace_ray(observation('B',-.4,[self.other]));tx.commit()
        self.assertAlmostEqual(self.s.a_data.flat[self.center],.8)
        self.assertAlmostEqual(self.s.a_neighbors.flat[self.center],-.4)
        self.assertAlmostEqual(self.s.a.flat[self.center],.4)
        self.assertAlmostEqual(self.s.a_neighbors.flat[self.other],.8)
        self.assertAlmostEqual(self.s.a.flat[self.other],0.)
        self.assertEqual(self.s.N.flat[self.center],1);self.s.validate()

    def test_more_observations_reduce_relative_smoothing(self):
        tx=self.s.transaction()
        tx.replace_ray(observation('A',.8,[self.center]));tx.replace_ray(observation('B',.8,[self.center]))
        tx.replace_ray(observation('neighbor',-.4,[self.other]));tx.commit()
        self.assertAlmostEqual(self.s.a.flat[self.center],.56)
        self.assertEqual(self.s.N.flat[self.center],2)

    def test_no_observed_neighbors_uses_zero_and_no_fake_votes(self):
        tx=self.s.transaction();tx.replace_ray(observation('A',.9,[self.center]));tx.commit()
        self.assertEqual(self.s.a_neighbors.flat[self.center],0.)
        self.assertAlmostEqual(self.s.a.flat[self.center],.6)
        self.assertEqual(self.s.N.flat[self.center],1)
        unvisited=self.other
        self.assertAlmostEqual(self.s.a_neighbors.flat[unvisited],.9)
        self.assertEqual(self.s.a.flat[unvisited],0.)
        self.assertEqual(self.s.N.flat[unvisited],0)

    def test_neighbor_mean_is_not_weighted_by_neighbor_observation_count(self):
        left=int(np.ravel_multi_index((1,2,1),self.g.shape))
        tx=self.s.transaction();tx.replace_ray(observation('center',0.,[self.center]))
        tx.replace_ray(observation('left',.2,[left]))
        for i in range(3):tx.replace_ray(observation(f'right_{i}',.6,[self.other]))
        tx.commit();self.assertAlmostEqual(self.s.a_neighbors.flat[self.center],.4)

    def test_last_ray_leaves_only_previously_traversed_cell_borrows_and_no_spread(self):
        third=int(np.ravel_multi_index((4,2,1),self.g.shape))
        tx=self.s.transaction();tx.replace_ray(observation('A',.8,[self.center]));tx.replace_ray(observation('B',.2,[self.other,third]));tx.commit()
        tx=self.s.transaction();tx.replace_ray(observation('B',.2,[]));tx.commit()
        self.assertEqual(self.s.N.flat[self.other],0);self.assertEqual(self.s.A.flat[self.other],0.)
        self.assertEqual(self.s.a_data.flat[self.other],0.)
        self.assertAlmostEqual(self.s.a.flat[self.other],.8)
        self.assertEqual(self.s.a_neighbors.flat[third],0.)
        self.assertEqual(self.s.a.flat[third],0.)
        self.s.validate()

    def test_no_data_anywhere_returns_zero_even_for_previously_traversed(self):
        tx=self.s.transaction();tx.replace_ray(observation('A',.8,[self.center]));tx.commit()
        tx=self.s.transaction();tx.replace_ray(observation('A',.8,[]));tx.commit()
        self.assertTrue(self.s.ever_traversed.flat[self.center])
        np.testing.assert_array_equal(self.s.a,0.)

    def test_lambda_zero_is_exact_arithmetic(self):
        c=deepcopy(self.c);c['spatial_smoothing']['lambda']=0.
        zero=ModelState(self.g,c);legacy=ModelState(self.g)
        rays=[observation('A',.8,[self.center,self.other]),observation('B',-.4,[self.other])]
        for s in (zero,legacy):
            tx=s.transaction()
            for ray in rays:tx.replace_ray(ray)
            tx.commit()
        np.testing.assert_array_equal(zero.a,legacy.a)
        np.testing.assert_array_equal(zero.slowness,legacy.slowness)

    def test_voxel_and_ray_update_order_does_not_change_results(self):
        rays=[observation('A',.8,[self.center]),observation('B',-.4,[self.other]),observation('C',-.2,[self.other])]
        states=[]
        for sequence in (rays,rays[::-1]):
            s=ModelState(self.g,self.c);tx=s.transaction()
            for ray in sequence:tx.replace_ray(ray)
            tx.commit();states.append(s)
        for key in ('a_data','a_neighbors','a','A','N'):
            np.testing.assert_array_equal(getattr(states[0],key),getattr(states[1],key))

    def test_original_scalars_are_not_rescaled_or_clipped_and_no_double_count(self):
        tx=self.s.transaction()
        with self.assertRaisesRegex(ValueError,'Nonfinite'):tx.replace_ray(observation('bad',np.nan,[self.center]))
        self.assertFalse(tx.cells)
        for value in (2.,-3.,2.):tx.replace_ray(observation('A',value,[self.center]))
        tx.commit();self.assertEqual(self.s.N.flat[self.center],1)
        self.assertEqual(self.s.a_data.flat[self.center],2.)
        self.assertAlmostEqual(self.s.a.flat[self.center],2./1.5)
        self.s.validate()

    def test_trials_have_independent_neighbor_changes_and_history(self):
        tx=self.s.transaction();tx.replace_ray(observation('A',.8,[self.center]));tx.replace_ray(observation('B',.4,[self.other]));tx.commit()
        first=self.s.transaction();second=self.s.transaction()
        first.replace_ray(observation('A',-.8,[self.center]));second.replace_ray(observation('A',.2,[self.center]))
        self.assertNotEqual(first.overlay_a(np.array([self.other]))[0],second.overlay_a(np.array([self.other]))[0])
        self.assertAlmostEqual(self.s.a_data.flat[self.center],.8)
        self.assertIn(self.other,first.changed_cells())
        self.assertNotIn(self.other,first.cells)

    def test_checkpoint_retains_raw_fields_and_unobserved_history(self):
        tx=self.s.transaction();tx.replace_ray(observation('A',.8,[self.center]));tx.replace_ray(observation('B',.2,[self.other]));tx.commit()
        tx=self.s.transaction();tx.replace_ray(observation('B',.2,[]));tx.commit()
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'state.hd5';save(p,self.s,self.c,dict(queue=['event']))
            recovered,meta=load(p,self.g,self.c)
            for key in ('a','a_data','a_neighbors','N','ever_traversed'):
                np.testing.assert_array_equal(getattr(recovered,key),getattr(self.s,key))
            tx=recovered.transaction();tx.replace_ray(observation('A',-.8,[self.center]));tx.commit()
            self.assertAlmostEqual(recovered.a.flat[self.other],-.8);self.assertEqual(recovered.N.flat[self.other],0)
            recovered.validate()

    def test_incremental_field_matches_full_including_neighbor_only_changes(self):
        tx=self.s.transaction();tx.replace_ray(observation('A',.8,[self.center]));tx.replace_ray(observation('B',.4,[self.other]));tx.commit()
        solver=Eikonal(self.g,self.c['solver']);old=solver.solve(self.s,self.e.reference.xyz)
        tx=self.s.transaction();tx.replace_ray(observation('A',-.8,[self.center]))
        inc=solver.solve(tx,self.e.reference.xyz,old);full=solver.solve(tx,self.e.reference.xyz,force_full=True)
        np.testing.assert_allclose(inc.times,full.times,rtol=0,atol=1e-10)
        all_cells=np.arange(self.s.a.size)
        expected=(solver.cell_map@tx.slowness_values(all_cells)).reshape(solver.shape)
        np.testing.assert_allclose(inc.nodal_slowness,expected,rtol=0,atol=1e-15)

if __name__=='__main__':unittest.main()
