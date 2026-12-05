"""Full-reference equivalence, dynamic increases/decreases and source resets."""
import tempfile
from pathlib import Path
import unittest
import numpy as np
from eikonal_inversion.solver import Solver
from incremental_eikonal_inversion.eikonal import Eikonal
from incremental_eikonal_inversion.state import ModelState
from incremental_eikonal_inversion.storage import save, load
from .helpers import problem


class SolverTests(unittest.TestCase):
    def setUp(self):
        self.c, self.g, self.e = problem()
        self.f = Eikonal(self.g,self.c['solver'])
        self.x = self.e.reference.xyz
        self.s = self.g.reference.copy()

    def test_full_matches_existing_forward_not_its_gradients(self):
        a = self.f.solve(self.s,self.x)
        old = Solver(self.g.shape,self.g.origin,self.g.spacing).solve(self.s,self.x)
        np.testing.assert_allclose(a.times,old.times,rtol=0,atol=2e-14)

    def test_off_grid_source_and_receiver_and_virtual_zero(self):
        a = self.f.solve(self.s,self.x)
        times = self.f.sample(a,np.vstack([self.x,self.e.receivers]))
        self.assertEqual(times[0],0.); self.assertTrue((times[1:]>0).all())
        with self.assertRaises(ValueError):
            self.f.sample(a,np.array([[-1.,0.,0.]]))

    def test_homogeneous_times_converge_with_refinement(self):
        receiver=self.e.receivers[:1]
        exact=np.linalg.norm(receiver-self.x,axis=1)*.2
        errors=[]
        for r in (1,2):
            settings=dict(self.c['solver'],refinement=r)
            f=Eikonal(self.g,settings);a=f.solve(self.s,self.x)
            errors.append(abs(f.sample(a,receiver)[0]-exact[0]))
        self.assertLess(errors[1],errors[0])

    def test_incremental_increase_decrease_and_mixed_match_full(self):
        old=self.f.solve(self.s,self.x)
        for factor in (1.15,.85):
            slow=self.s.copy();slow[-2,-2,-2]*=factor
            inc=self.f.solve(slow,self.x,old);full=self.f.solve(slow,self.x,force_full=True)
            self.assertEqual(inc.mode,'incremental')
            np.testing.assert_allclose(inc.times,full.times,rtol=0,atol=1e-10)
            self.assertLess(inc.recomputed.sum(),inc.times.size)
        slow=self.s.copy();slow[-2,-2,-2]*=1.1;slow[-3,-2,-2]*=.9
        inc=self.f.solve(slow,self.x,old);full=self.f.solve(slow,self.x,force_full=True)
        np.testing.assert_allclose(inc.times,full.times,rtol=0,atol=1e-10)

    def test_sequence_and_source_seed_slowness_change(self):
        rng=np.random.default_rng(42);old=self.f.solve(self.s,self.x);slow=self.s.copy()
        for k in range(6):
            index=tuple(int(rng.integers(n)) for n in self.g.shape)
            slow[index]*=rng.uniform(.85,1.15)
            inc=self.f.solve(slow,self.x,old);full=self.f.solve(slow,self.x,force_full=True)
            np.testing.assert_allclose(inc.times,full.times,rtol=0,atol=1e-9)
            old=inc

    def test_moving_source_uses_explicit_full_boundary_reset(self):
        old=self.f.solve(self.s,self.x)
        field=self.f.solve(self.s,self.x+[.2,.1,.1],old)
        self.assertEqual(field.mode,'full');self.assertIn('source',field.reason)
        independent=self.f.solve(self.s,self.x+[.2,.1,.1],force_full=True)
        np.testing.assert_array_equal(field.times,independent.times)

    def test_same_model_source_hits_cache_and_does_not_mutate_field(self):
        first=self.f.solve(self.s,self.x);second=self.f.solve(self.s,self.x)
        self.assertIs(first,second);self.assertEqual(self.f.stats['cache_hits'],1)
        with self.assertRaises(ValueError):
            first.times[0,0,0]=123.

    def test_cache_size_and_checkpoint_restore(self):
        for i in range(5):
            self.f.solve(self.s,self.x+[i*.03,0.,0.])
        self.assertEqual(len(self.f.cache),self.c['solver']['cache_entries'])
        state=ModelState(self.g)
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'state.hd5';save(p,state,self.c,{},self.f)
            f=Eikonal(self.g,self.c['solver']);load(p,self.g,self.c,f)
            old=f.stats['cache_hits'];f.solve(self.s,self.x+[.12,0.,0.])
            self.assertEqual(f.stats['cache_hits'],old+1)

    def test_large_change_uses_full_fallback(self):
        old=self.f.solve(self.s,self.x);self.f.settings['invalidation_fallback_fraction']=.01
        field=self.f.solve(self.s*1.1,self.x,old)
        self.assertEqual(field.mode,'full');self.assertEqual(field.reason,'large dependency cone')

    def test_memory_budget_checked_before_solving(self):
        c=dict(self.c['solver'],cache_entries=10000,max_memory_mb=1)
        with self.assertRaises(MemoryError):
            Eikonal(self.g,c)

if __name__ == '__main__':
    unittest.main()
