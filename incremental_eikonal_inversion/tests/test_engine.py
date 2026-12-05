"""One common source, exact all-station objectives, search isolation and restart."""
from dataclasses import replace
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import optuna
from incremental_eikonal_inversion.data import Hypothesis
from incremental_eikonal_inversion.engine import Candidate, candidate, mse, GeometryNotSettled, affected_events
from incremental_eikonal_inversion.eikonal import Eikonal
from incremental_eikonal_inversion.evaluation import evaluate, metrics
from incremental_eikonal_inversion.search import search, bounds, narrowed, suggest
from incremental_eikonal_inversion.state import ModelState
from incremental_eikonal_inversion.rays import extract, approximate_time
from .helpers import problem


class EngineTests(unittest.TestCase):
    def setUp(self):
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        self.c,self.g,self.e=problem()
        self.f=Eikonal(self.g,self.c['solver']);self.s=ModelState(self.g)
        t=self.f.sample(self.f.solve(self.s,self.e.reference.xyz),self.e.receivers)
        self.e=replace(self.e,observed=t)

    def test_one_common_origin_and_time_only_change_reuses_field(self):
        field=self.f.solve(self.s,self.e.reference.xyz);n=self.f.stats['full_solves']
        h=Hypothesis(self.e.reference.xyz,.3)
        value=mse(self.e,h,self.f.solve(self.s,h.xyz),self.f)
        self.assertAlmostEqual(value,.09)
        self.assertEqual(self.f.stats['full_solves'],n)
        rays=extract(self.f,field,self.e,h,{'S1':1.,'S2':2.},self.c['rays'],self.s)
        for r in rays:
            np.testing.assert_array_equal(r.path[-1],h.xyz)
        self.assertNotEqual(rays[0].contribution,rays[1].contribution)

    def test_objective_is_mean_not_sum_and_uses_every_station(self):
        e=replace(self.e,observed=self.e.observed+[0.,2.])
        value=mse(e,e.reference,self.f.solve(self.s,e.reference.xyz),self.f)
        self.assertAlmostEqual(value,2.)

    def test_trial_does_not_change_base_and_final_field_matches_votes(self):
        r=candidate(self.s,self.e,self.e.reference,dict(S1=-.1,S2=-.1),{self.e.id:self.e},self.f,self.c)
        self.assertEqual(len(self.s.rays),0);np.testing.assert_array_equal(self.s.N,0)
        nodal=self.f.node_values(r.transaction)
        np.testing.assert_allclose(nodal,r.field.nodal_slowness,rtol=0,atol=1e-14)
        r.transaction.commit();self.s.validate()

    def test_geometry_failure_keeps_base_untouched(self):
        c=dict(self.c);c['processing']=dict(c['processing'],max_geometry_passes=1)
        with self.assertRaises(GeometryNotSettled):
            candidate(self.s,self.e,self.e.reference,dict(S1=-1.,S2=-1.),{self.e.id:self.e},self.f,c)
        np.testing.assert_array_equal(self.s.a,0);self.assertEqual(self.s.rays,{})

    def test_other_active_events_are_in_candidate_score(self):
        e2=replace(self.e,id='second',observed=self.e.observed+[1.,1.])
        first=candidate(self.s,self.e,self.e.reference,dict(S1=0.,S2=0.),{self.e.id:self.e},self.f,self.c)
        first.transaction.commit()
        result=candidate(self.s,e2,e2.reference,dict(S1=0.,S2=0.),{self.e.id:self.e,e2.id:e2},self.f,self.c)
        self.assertEqual(set(result.losses),{self.e.id,e2.id})
        self.assertAlmostEqual(result.score,result.losses[e2.id]+result.losses[self.e.id])

    def test_affected_detection_checks_fields_outside_old_membership(self):
        first=candidate(self.s,self.e,self.e.reference,dict(S1=0.,S2=0.),{self.e.id:self.e},self.f,self.c)
        first.transaction.commit()
        # A stale saved time must be detected even when there are no directly
        # shared changed cells. Production repair evaluates all active sources.
        r=self.s.rays[self.e.id,'S1']
        self.s.rays[r.id]=replace(r,travel_time=r.travel_time+1.)
        result=affected_events(self.s,np.array([],dtype=int),self.f,{self.e.id:self.e},self.c)
        self.assertIn(self.e.id,result)

    def test_frozen_ray_estimate_uses_its_own_saved_model(self):
        field=self.f.solve(self.s,self.e.reference.xyz)
        ray=extract(self.f,field,self.e,self.e.reference,dict(S1=0.,S2=0.),self.c['rays'],self.s)[0]
        tx=self.s.transaction();tx.replace_ray(replace(ray,contribution=.1))
        estimate=approximate_time(ray,self.s,tx)
        expected=ray.travel_time+sum(length*(tx.slowness_values(np.array([cell]))[0]-ray.sampled_slowness[cell])
                                      for cell,length in ray.lengths.items())
        self.assertAlmostEqual(estimate,expected)

    def test_narrowed_proposals_stay_in_original_sphere_and_time_window(self):
        original=bounds(self.f,self.e,self.c)
        h=Hypothesis(original.center+[original.radius*.65,0,0],original.time_upper*.8)
        region=narrowed(original,h,self.c)
        for i in range(25):
            t=optuna.trial.FixedTrial(dict(X=(region.lower[0]+region.upper[0])/2,
                                          Y=original.center[1],Z=original.center[2],t0=h.t0))
            self.assertTrue(original.contains(suggest(t,region)))

    def test_search_restarts_each_trial_from_same_state_and_resume_skips_completed(self):
        c=dict(self.c);c['search']=dict(c['search'],trials=3,minimum_trials=3)
        seen=[]
        def fake(base,event,h,params,by_id,solver,config):
            seen.append((base.a.copy(),base.N.copy()))
            return Candidate(base.transaction(),h,params,1.,{event.id:1.},self.f.solve(base,h.xyz),1,{})
        with tempfile.TemporaryDirectory() as d,patch('incremental_eikonal_inversion.search.candidate',fake):
            args=(self.s,self.e,{self.e.id:self.e},self.f,c,Path(d))
            search(*args,relocate=False);before=len(seen);search(*args,relocate=False)
            self.assertEqual(len(seen),before+1) # best decoded/evaluated, not re-optimized trials
            self.assertEqual(before,4) # 3 trials + best evaluation
            for a,n in seen:
                np.testing.assert_array_equal(a,0);np.testing.assert_array_equal(n,0)
            self.assertEqual(self.s.rays,{})

    def test_heldout_evaluation_never_adds_ray_or_changes_means(self):
        with tempfile.TemporaryDirectory() as d:
            output=evaluate(self.s,[self.e],self.f,self.c,Path(d),relocate=True)
            self.assertAlmostEqual(output['catalog']['mse'],0.)
            self.assertEqual(self.s.version,0);self.assertFalse(self.s.rays)

    def test_metrics_use_equal_total_event_weight(self):
        output=metrics([np.array([2.]),np.zeros(9)])
        self.assertEqual(output['mse'],2.);self.assertEqual(output['station_weighted_mse'],.4)

if __name__ == '__main__':
    unittest.main()
