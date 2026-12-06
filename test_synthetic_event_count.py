"""Scientific invariants for the separate temporary-lock scaling experiment."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
import numpy as np

from incremental_eikonal_inversion.tests.helpers import problem
from incremental_eikonal_inversion.data import Hypothesis
from incremental_eikonal_inversion.state import Ray
from synthetic_event_count import ResearchState, coverage, fingerprint, restore, save_checkpoint
from synthetic_fast_forward import FastEikonal,CachedRayTracing
from incremental_eikonal_inversion.rays import extract


class TemporaryLocks(unittest.TestCase):
    def setUp(self):
        self.config,self.grid,_=problem((3,3,3))
        self.config['spatial_smoothing'].update(enabled=False,**{'lambda':0.})
        self.h=Hypothesis(np.array([.2,.3,.2]),0.)
        def ray(e,s,a,lengths):
            return Ray(e,s,a,np.array([[.2,.3,.2],[.4,.4,.4]]),lengths,1.,0.)
        self.ray=ray
        rays=[ray('E0','S1',.4,{0:.2,1:.3}),ray('E1','S1',1.2,{0:.3,2:.3})]
        self.state=ResearchState(self.grid,self.config,{r.id:r for r in rays},{'E0':self.h,'E1':self.h})

    def test_temporary_lock_and_new_event_unlock(self):
        view=self.state.view('E0');self.assertTrue(view.lock_mask.flat[0])
        tx=view.transaction();tx.replace_ray(replace(self.state.rays['E0','S1'],contribution=-.8))
        self.assertEqual(tx.overlay_a(np.array([0]))[0],.8)
        accepted=self.state.accept(SimpleNamespace(transaction=tx,hypothesis=self.h),self.config,'E0')
        self.assertEqual(accepted.a.flat[0],.8)
        self.assertAlmostEqual(accepted.a_data.flat[0],.2)
        self.assertFalse(accepted.lock_mask.any())
        new=accepted.view().transaction();new.replace_ray(self.ray('E2','S1',-.4,{0:.4}))
        self.assertAlmostEqual(new.overlay_a(np.array([0]))[0],0.)
        self.assertEqual(new.raw_values(np.array([0]))[1][0],3)

    def test_independent_trials_and_departure(self):
        before=fingerprint(self.state);view=self.state.view('E0')
        first=view.transaction();second=view.transaction()
        first.replace_ray(replace(self.state.rays['E0','S1'],contribution=-1.,lengths={1:.2}))
        second.replace_ray(replace(self.state.rays['E0','S1'],contribution=1.5))
        self.assertEqual(first.overlay_a(np.array([0]))[0],.8)
        self.assertNotEqual(first.overlay_a(np.array([1]))[0],second.overlay_a(np.array([1]))[0])
        self.assertEqual(before,fingerprint(self.state))

    def test_counts_are_events_not_rays(self):
        rays=dict(self.state.rays);r=self.ray('E0','S2',.2,{0:.1});rays[r.id]=r
        self.assertEqual(coverage(rays,self.grid.shape).flat[0],2)

    def test_materialized_field_and_checkpoint(self):
        view=self.state.view('E0');tx=view.transaction()
        tx.replace_ray(replace(self.state.rays['E0','S1'],contribution=-.8))
        state=self.state.accept(SimpleNamespace(transaction=tx,hypothesis=self.h),self.config,'E0')
        solver=FastEikonal(self.grid,self.config['solver'])
        new=state.view().transaction();new.replace_ray(self.ray('E2','S1',-.4,{0:.4}))
        ids=np.arange(state.a.size)
        np.testing.assert_allclose(solver.node_values(new),
            (solver.cell_map@new.slowness_values(ids)).reshape(solver.shape),rtol=0,atol=1e-15)
        with TemporaryDirectory() as d:
            path=Path(d)/'checkpoint.hd5';save_checkpoint(path,state,{'next_event':2},self.grid.reference)
            loaded,meta=restore(path,self.grid,self.config)
            self.assertEqual(meta['next_event'],2)
            self.assertEqual(fingerprint(state),fingerprint(loaded))
            np.testing.assert_array_equal(state.slowness,loaded.slowness)

    def test_exact_ray_cache_updates_time_and_parameters(self):
        c,g,event=problem((5,5,4));solver=FastEikonal(g,c['solver'])
        state=ResearchState(g,c);field=solver.solve(state,event.reference.xyz)
        cached=CachedRayTracing()
        for t0,values in ((0.,[.2,.3]),(.03,[-.4,.1])):
            h=Hypothesis(event.reference.xyz,t0);p=dict(zip(event.stations,values))
            expected=extract(solver,field,event,h,p,c['rays'],state)
            actual=cached(solver,field,event,h,p,c['rays'],state)
            for a,b in zip(actual,expected):
                np.testing.assert_array_equal(a.path,b.path)
                self.assertEqual(a.lengths,b.lengths)
                self.assertEqual(a.contribution,b.contribution)
                self.assertEqual(a.residual,b.residual)
                self.assertEqual(a.sampled_slowness,b.sampled_slowness)
        self.assertEqual(cached.hits,1)


if __name__=='__main__':unittest.main()
