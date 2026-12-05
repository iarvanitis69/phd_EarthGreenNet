"""Active means, replacement, sparse isolation, exact checkpoint restart."""
from pathlib import Path
import tempfile
import unittest
import numpy as np
from incremental_eikonal_inversion.state import ModelState, Ray
from incremental_eikonal_inversion.storage import save, load
from incremental_eikonal_inversion.engine import AffectedQueue
from .helpers import problem


def ray(sid='S1', value=2., cells=(0, 1)):
    return Ray('event', sid, value, np.array([[.1,.2,.3],[.2,.3,.4]]),
               {int(i): .1 for i in cells}, 1., 0.)


class StateTests(unittest.TestCase):
    def setUp(self):
        self.c, self.g, self.e = problem()
        self.s = ModelState(self.g)

    def test_initial_zero_is_not_a_vote(self):
        np.testing.assert_array_equal(self.s.N, 0)
        np.testing.assert_array_equal(self.s.A, 0)
        np.testing.assert_allclose(self.s.slowness, self.g.reference, rtol=0, atol=1e-16)
        tx = self.s.transaction(); tx.replace_ray(ray(value=3.)); tx.commit()
        self.assertEqual(self.s.N.flat[0], 1); self.assertEqual(self.s.a.flat[0], 3.)

    def test_fiftieth_ray_has_weight_one_fiftieth(self):
        tx = self.s.transaction()
        for i in range(49):
            tx.replace_ray(ray(str(i), 1.))
        tx.commit()
        tx = self.s.transaction(); tx.replace_ray(ray('new', 3.)); tx.commit()
        self.assertEqual(self.s.N.flat[0], 50)
        self.assertAlmostEqual(self.s.a.flat[0], 1+2/50)
        self.s.validate()

    def test_same_ray_replaces_not_counts(self):
        for value in (2., 4., 4.):
            tx = self.s.transaction(); tx.replace_ray(ray(value=value)); tx.commit()
        self.assertEqual(self.s.N.flat[0], 1); self.assertEqual(self.s.A.flat[0], 4.)
        self.s.validate()

    def test_added_removed_common_and_empty_cell_returns_reference(self):
        tx = self.s.transaction(); tx.replace_ray(ray(cells=(0,1))); tx.commit()
        tx = self.s.transaction(); tx.replace_ray(ray(value=4., cells=(1,2)))
        self.assertEqual(tx.deltas['event','S1'], dict(added={2}, removed={0}, common={1}))
        tx.commit()
        self.assertEqual(self.s.a.flat[0], 0.); self.assertEqual(self.s.N.flat[0], 0)
        self.assertAlmostEqual(self.s.slowness.flat[0], self.g.reference.flat[0])
        self.assertEqual(self.s.N.flat[1], 1); self.assertEqual(self.s.N.flat[2], 1)
        self.s.validate()

    def test_shared_mean_replaces_only_own_contribution(self):
        tx = self.s.transaction(); tx.replace_ray(ray(value=2.)); tx.replace_ray(ray('S2',6.)); tx.commit()
        tx = self.s.transaction(); tx.replace_ray(ray(value=-2.)); tx.commit()
        self.assertEqual(self.s.N.flat[0], 2); self.assertEqual(self.s.a.flat[0], 2.)

    def test_repeated_cell_length_is_one_vote(self):
        tx = self.s.transaction(); first = ray(); tx.replace_ray(first)
        second = ray(); second.lengths[0] = 9.; tx.replace_ray(second); tx.commit()
        self.assertEqual(self.s.N.flat[0], 1); self.assertEqual(self.s.rays[first.id].lengths[0], 9.)

    def test_trials_are_sparse_and_independent(self):
        first = self.s.transaction(); second = self.s.transaction()
        first.replace_ray(ray(value=3.)); second.replace_ray(ray(value=-3.))
        self.assertEqual(len(first.cells), 2)
        np.testing.assert_array_equal(self.s.a, 0)
        self.assertEqual(second.overlay_a(np.array([0]))[0], -3.)
        first.rays['event','S1'].path[:] = 99.
        self.assertFalse(np.array_equal(first.rays['event','S1'].path, second.rays['event','S1'].path))
        first.commit()
        with self.assertRaisesRegex(RuntimeError, 'Stale'):
            second.commit()

    def test_equal_a_at_different_depth_need_not_equal_slowness(self):
        self.g.reference[:, :, 0] = .25; self.g.minimum[:, :, 0] = .2; self.g.maximum[:, :, 0] = .3
        self.assertNotEqual(self.s.slowness[0,0,0], self.s.slowness[0,0,1])

    def test_queue_deduplicates_and_preserves_order(self):
        q = AffectedQueue(['a','b','a']); q.extend(['c','b'])
        self.assertEqual(list(q.pending), ['a','b','c'])
        self.assertEqual(q.pop(), 'a'); q.extend(['a'])
        self.assertEqual(list(q.pending), ['b','c','a'])

    def test_checkpoint_roundtrip_and_replacing_after_resume(self):
        tx = self.s.transaction(); tx.replace_ray(ray()); tx.hypotheses['event'] = self.e.reference; tx.commit()
        self.s.reprocessings['event'] = 2
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)/'state.hd5'; save(p,self.s,self.c,dict(next_event=1,queue=['event']))
            recovered, meta = load(p,self.g,self.c)
            self.assertEqual(meta['queue'], ['event']); self.assertEqual(meta['next_event'], 1)
            self.assertEqual(recovered.reprocessings['event'], 2)
            tx = recovered.transaction(); tx.replace_ray(ray(value=5.)); tx.commit()
            self.assertEqual(recovered.N.flat[0], 1); recovered.validate()

    def test_bad_config_checkpoint_is_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'state.hd5'; save(p,self.s,self.c,{})
            c=dict(self.c, config_id='different')
            with self.assertRaisesRegex(ValueError, 'configuration'):
                load(p,self.g,c)

    def test_nonfinite_and_out_of_grid_contributions_rejected(self):
        tx=self.s.transaction()
        with self.assertRaises(ValueError):
            tx.replace_ray(ray(value=np.nan))
        with self.assertRaises(ValueError):
            tx.replace_ray(ray(cells=(-1,)))

if __name__ == '__main__':
    unittest.main()
