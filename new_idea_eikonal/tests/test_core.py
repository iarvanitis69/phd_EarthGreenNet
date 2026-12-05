"""No real data, GPU or network required by the automated CPU suite."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from new_idea_eikonal.settings import load_config
from new_idea_eikonal.verification import small_problem,numerical_checks
from new_idea_eikonal.forward.eikonal import Forward
from new_idea_eikonal.model.slowness import fields,from_slowness
from new_idea_eikonal.loss.total_loss import Objective
from new_idea_eikonal.loss.data_loss import residual
from new_idea_eikonal.forward.traveltimes import predicted_arrivals
from new_idea_eikonal.forward.ray_tracing import voxel_lengths,trace
from new_idea_eikonal.spacetime.search_bounds import build_region
from new_idea_eikonal.spacetime.hypoinverse import Hypothesis,utc
from new_idea_eikonal.spacetime.optuna_search import search
from new_idea_eikonal.training.event_loop import process_event
from new_idea_eikonal.training.trial_runner import run_trial,contexts_for
from new_idea_eikonal.training.checkpoint import save,load,field_hash
from new_idea_eikonal.optimizers.common import Result,optimize
from new_idea_eikonal.data.origins import consistent

class CoreTests(unittest.TestCase):
    def setUp(self):
        self.c=load_config();self.c['device']='cpu'
        self.g,self.events,self.truth,self.sources=small_problem(self.c)
        self.e=self.events[0];self.f=Forward(self.g,self.c)

    def test_initialization_and_inverse_mapping(self):
        s,ds=fields(np.zeros(self.g.shape),self.g)
        np.testing.assert_array_equal(s,(self.g.minimum+self.g.maximum)/2)
        self.assertFalse(np.allclose(s,self.g.reference))
        np.testing.assert_allclose(from_slowness(s,self.g),0,atol=1e-14)
        self.assertTrue((ds>0).all())

    def test_station_aggregate_and_common_origin(self):
        s,_=fields(np.zeros(self.g.shape),self.g)
        predicted,_=predicted_arrivals(self.f,s,self.e,self.e.reference)
        h=Hypothesis(self.e.reference.xyz.copy(),self.e.reference.t0+.3)
        other,_=predicted_arrivals(self.f,s,self.e,h)
        np.testing.assert_allclose(other-predicted,.3,atol=1e-15)
        r,w=residual(self.e,predicted)
        self.assertAlmostEqual(float(np.sum((w*r)**2)),float(np.mean((predicted-self.e.observed)**2)))
        self.assertEqual(len(r),len(self.e.stations))

    def test_time_only_cache_source_and_field_invalidation(self):
        s,_=fields(np.zeros(self.g.shape),self.g);h=self.e.reference
        predicted_arrivals(self.f,s,self.e,h);count=self.f.solves
        predicted_arrivals(self.f,s,self.e,Hypothesis(h.xyz,h.t0+.1));self.assertEqual(self.f.solves,count)
        predicted_arrivals(self.f,s,self.e,Hypothesis(h.xyz+[.001,0,0],h.t0));self.assertEqual(self.f.solves,count+1)
        predicted_arrivals(self.f,s*1.001,self.e,h);self.assertEqual(self.f.solves,count+2)

    def test_first_and_second_event_trials_are_independent(self):
        seen=[]
        def fake(objective,initial,method,config):
            seen.append(initial.copy());initial[:]=len(seen)
            return Result(initial.copy(),dict(total=1.),[], 'fixture',0,0,0.)
        base=np.zeros(self.g.shape);all_events={e.id:e for e in self.events}
        with patch('new_idea_eikonal.training.trial_runner.optimize',fake):
            first=run_trial(base,self.e,self.e.reference,{},all_events,self.f,'lsqr',self.c)
            run_trial(base,self.e,self.e.reference,{},all_events,self.f,'lsqr',self.c)
            next_base=first.a.copy()
            for _ in range(2):run_trial(next_base,self.events[1],self.events[1].reference,
                {self.e.id:self.e.reference},all_events,self.f,'lsqr',self.c)
        np.testing.assert_array_equal(seen[0],0);np.testing.assert_array_equal(seen[1],0)
        np.testing.assert_array_equal(seen[2],1);np.testing.assert_array_equal(seen[3],1)
        np.testing.assert_array_equal(base,0);np.testing.assert_array_equal(next_base,1)
        self.assertFalse(np.shares_memory(first.a,base))

    def test_selected_field_is_only_event_transfer(self):
        def fake(*args):return np.ones(self.g.shape)*7,self.e.reference,dict()
        base=np.zeros(self.g.shape)
        result,selected,_=process_event(base,self.e,{}, {},self.f,'lsqr',self.c,Path('.'),fake)
        np.testing.assert_array_equal(base,0);np.testing.assert_array_equal(result,7)
        self.assertIn(self.e.id,selected)

    def test_replay_is_all_previously_selected_training_events(self):
        by_id={e.id:e for e in self.events};previous={e.id:e.reference for e in self.events[1:]}
        contexts=contexts_for(self.e,self.e.reference,previous,by_id,self.c)
        self.assertEqual(len(contexts),3)
        self.assertAlmostEqual(sum(c[2] for c in contexts[1:]),self.c['loss']['previous_events_weight'])
        a=np.zeros(self.g.shape);o=Objective(self.f,contexts,self.c)
        f,_,m=o.evaluate(a,False)
        self.assertAlmostEqual(f,m['data']+self.c['loss']['previous_events_weight']*m['replay_mean']+
                               m['spatial_weighted']+m['prior_weighted'])

    def test_checkpoint_roundtrip_keeps_next_event_and_nonzero_model(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'state.npz';a=np.full(self.g.shape,2.)
            save(p,a,dict(epoch=2,event_index=1,selected={self.e.id:dict(xyz=self.e.reference.xyz,t0=self.e.reference.t0)}))
            restored,state=load(p)
            np.testing.assert_array_equal(restored,a);self.assertEqual(state['event_index'],1)
            self.assertEqual(state['epoch'],2);self.assertIn(self.e.id,state['selected'])

    def test_epoch_resume_starts_at_pending_event_with_selected_field(self):
        from new_idea_eikonal.training.epoch_loop import train
        c=deepcopy(self.c);c['training']['pilot_events']=2;c['training']['pilot_validation_events']=1
        splits=dict(training=[e.id for e in self.events[:2]],validation=[self.events[2].id],test=[])
        seen=[];interrupt=[True]
        def fake(base,event,selected,*args,**kwargs):
            seen.append((event.id,base.copy()))
            if event.id==self.events[1].id and interrupt[0]:raise KeyboardInterrupt
            copied=selected.copy();copied[event.id]=event.reference.copied()
            effort=dict(completed_trials=1,failed_trials=0,completed_trial_solves=0,
                        completed_trial_adjoint_calls=0,completed_optimizer_wall_s=0.)
            return base+.1,copied,dict(solves=0,wall_s=0.,termination='fixture',study_effort=effort)
        with tempfile.TemporaryDirectory() as d,patch('new_idea_eikonal.training.epoch_loop.process_event',fake):
            with self.assertRaises(KeyboardInterrupt):train(Path(d),self.g,self.events,splits,c,'lsqr',pilot=True)
            saved,state=load(Path(d)/'checkpoint.npz')
            self.assertEqual(state['event_index'],1);np.testing.assert_allclose(saved,.1)
            interrupt[0]=False
            final,_=train(Path(d),self.g,self.events,splits,c,'lsqr',pilot=True)
            np.testing.assert_allclose(final,.2)
            self.assertEqual([eid for eid,_ in seen],[self.events[0].id,self.events[1].id,self.events[1].id])
            np.testing.assert_allclose(seen[-1][1],.1)

    def test_adding_station_changes_common_loss_without_another_source(self):
        from dataclasses import replace
        s,_=fields(np.zeros(self.g.shape),self.g)
        values,_=predicted_arrivals(self.f,s,self.e,self.e.reference)
        observed=values.copy();observed[2]+=3.
        losses=[]
        for n in (2,3):
            e=replace(self.e,stations=self.e.stations[:n],receivers=self.e.receivers[:n],
                      weights=np.ones(n),observed=observed[:n])
            objective=Objective(self.f,[(e,self.e.reference,1.)],self.c)
            losses.append(objective.evaluate(np.zeros(self.g.shape),False)[2]['data'])
        self.assertAlmostEqual(losses[0],0.);self.assertAlmostEqual(losses[1],3.)

    def test_completed_optuna_trials_not_rerun_on_resume(self):
        c=deepcopy(self.c);c['search']['trials']=2;c['search']['minimum_trials']=1;seen=[]
        def fake(base,event,candidate,*args):
            if not seen:
                np.testing.assert_array_equal(candidate.xyz,event.reference.xyz)
                self.assertEqual(candidate.t0,event.reference.t0)
            else:
                baseline=json.loads((Path(d)/'initial_loss.json').read_text())
                self.assertEqual(baseline['trial'],0)
                self.assertEqual(baseline['initial_loss'],2.)
                self.assertEqual(baseline['score'],1.)
            seen.append(base.copy())
            return Result(base+.1,dict(total=1.),[],'fixture',0,0,0.,initial_loss=2.)
        with tempfile.TemporaryDirectory() as d,patch('new_idea_eikonal.spacetime.optuna_search.run_trial',fake):
            args=(Path(d),self.e,np.zeros(self.g.shape),{}, {e.id:e for e in self.events},self.f,'lsqr',c)
            first=search(*args);second=search(*args)
            self.assertEqual(len(seen),2);np.testing.assert_array_equal(first[0],second[0])
            for a in seen:np.testing.assert_array_equal(a,0)
            altered=list(args);altered[2]=np.ones(self.g.shape)
            with self.assertRaisesRegex(RuntimeError,'context changed'):search(*altered)

    def test_sphere_and_time_bounds(self):
        import optuna
        region=build_region(self.f,self.e,self.c)
        expected=.3*np.min(np.linalg.norm(self.e.receivers-self.e.reference.xyz,axis=1))
        self.assertAlmostEqual(region.radius,expected)
        self.assertEqual(self.e.reference.t0,0.)
        half_window=.2*abs(self.e.observed.min())
        self.assertAlmostEqual(region.time_lower,-half_window)
        self.assertAlmostEqual(region.time_upper,half_window)
        study=optuna.create_study(sampler=optuna.samplers.TPESampler(seed=42))
        for _ in range(20):
            trial=study.ask();h=region.suggest(trial);self.assertTrue(region.contains(h));study.tell(trial,1.)

    def test_repeated_source_disagreement_rejected(self):
        settings=self.c['origin_consistency'];t=utc('2025-01-01T00:00:00Z')
        consistent([1,2,3],t,[1,2,3],t,settings)
        with self.assertRaisesRegex(ValueError,'coordinates'):consistent([1,2,3],t,[2,2,3],t,settings)
        with self.assertRaisesRegex(ValueError,'times'):consistent([1,2,3],t,None,utc('2025-01-01T00:00:01Z'),settings)

    def test_segment_voxel_lengths(self):
        path=np.array([[.1,.2,.3],[1.7,.2,.3]])
        lengths=voxel_lengths(path,self.g)
        self.assertAlmostEqual(lengths.sum(),1.6)
        self.assertEqual(np.count_nonzero(lengths),3)

    def test_curved_ray_avoids_a_slow_block(self):
        from eikonal_inversion.data import Grid
        from new_idea_eikonal.forward.ray_tracing import value_gradient
        shape=(14,14,4);h=np.full(3,.2)
        centers=np.stack(np.meshgrid(*[(np.arange(n)+.5)*.2 for n in shape],indexing='ij'),axis=-1)
        ref=np.full(shape,.2)
        grid=Grid(centers,np.zeros(3),h,.8-centers[...,2],ref,ref*.8,ref*1.2)
        s=ref.copy();s[(centers[...,0]>.9)&(centers[...,0]<1.9)&(centers[...,1]>.2)&(centers[...,1]<1.)]=.8
        forward=Forward(grid,self.c);source=np.array([.13,.53,.37]);receiver=np.array([2.67,.53,.37])
        times,tape=forward.times(s,source,np.array([receiver]))
        path=trace(forward,tape,source,receiver,self.c['rays'])
        self.assertGreater(float(np.max(np.abs(path[:,1]-.53))),.1)
        np.testing.assert_allclose(path[0],receiver);np.testing.assert_allclose(path[-1],source)
        self.assertAlmostEqual(voxel_lengths(path,grid).sum(),np.linalg.norm(np.diff(path,axis=0),axis=1).sum())
        values=[value_gradient(tape.times,p,forward.solver)[0] for p in path[:-1]]
        self.assertTrue((np.diff(values)<1e-12).all())

    def test_discrete_adjoint_jvp_homogeneous_and_ray_time(self):
        report=numerical_checks(self.c)
        self.assertTrue(report['passed'],report)

    def test_both_optimizers_reduce_the_same_objective(self):
        c=deepcopy(self.c);c['optimizer']['max_iterations']=3
        for method in ('lsqr','lbfgsb'):
            objective=Objective(self.f,[(self.e,self.e.reference,1.)],c);a=np.zeros(self.g.shape)
            before=objective.evaluate(a,False)[0]
            result=optimize(objective,a,method,c)
            self.assertLess(result.metrics['total'],before)
            self.assertTrue((np.abs(result.a)<=c['optimizer']['a_bound']).all())

if __name__=='__main__':unittest.main()
