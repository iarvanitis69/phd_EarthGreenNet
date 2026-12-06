"""Physical-state, cycle-scope, complete logging and immutable restore checks."""
from __future__ import annotations

from contextlib import redirect_stdout
from copy import deepcopy
from dataclasses import replace
import gzip
import hashlib
import io
import json
import random
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import h5py
import numpy as np
import optuna

from eikonal_observability import ObservedSolver,TrialLogger,IterationArchive,cycle_summary,RotatingTrialConsole
from incremental_eikonal_inversion.engine import candidate,GeometryNotSettled
from incremental_eikonal_inversion.tests.helpers import problem
from incremental_eikonal_inversion.data import Hypothesis
from synthetic_event_count import ResearchState,save_checkpoint,restore,optimize,fingerprint
from synthetic_fast_forward import FastEikonal
from restore_eikonal_iteration import restore_fork


def signature(value,*,length=1.,travel=1.):
    return dict(a=np.array([[[value]]]),a_data=np.array([[[value]]]),N=np.ones((1,1,1),int),
        ray_ids=[['E','S']],cells=[[0]],lengths=np.array([length]),event_ids=['E'],xyz=np.zeros((1,3)),
        t0=np.zeros(1),travel=np.array([travel]),loss=1.)


class CompletedIterationCycles(unittest.TestCase):
    def test_console_rotation_preserves_every_character(self):
        with TemporaryDirectory() as d:
            path=Path(d)/'console.log';text=''
            with RotatingTrialConsole(path,max_bytes=80) as stream:
                for i in range(25):
                    line=f'VOXEL {i} πλήρης εγγραφή\n';text+=line;stream.write(line)
            actual=''
            for archive in sorted(Path(d).glob('console_*.log.gz')):
                with gzip.open(archive,'rt') as stream:actual+=stream.read()
            actual+=path.read_text()
            self.assertEqual(actual,text)

    def test_complete_periods_not_each_return_or_trial(self):
        settings={};states=[signature(v) for v in (0.,1.,0.,1.,0.,1.,0.)]
        self.assertEqual(cycle_summary(states[:3],settings)['counter'],1)
        self.assertFalse(cycle_summary(states[:3],settings)['confirmed'])
        self.assertEqual(cycle_summary(states[:5],settings)['counter'],2)
        result=cycle_summary(states,settings)
        self.assertEqual((result['period'],result['counter']),(2,3));self.assertTrue(result['confirmed'])

    def test_period_four_and_stationarity(self):
        states=[signature(v) for v in (0.,1.,0.,2.,0.,1.,0.,2.,0.)]
        self.assertEqual(cycle_summary(states,{})['period'],4)
        self.assertEqual(cycle_summary(states,{})['counter'],2)
        same=cycle_summary([signature(0.) for _ in range(6)],{})
        self.assertTrue(same['stationary']);self.assertEqual(same['counter'],0)

    def test_same_cells_with_progress_are_not_a_cycle(self):
        self.assertEqual(cycle_summary([signature(v) for v in (.2,.1,.05,.025)],{})['counter'],0)
        changing_lengths=[signature(v,length=1.+i*.01) for i,v in enumerate((0.,1.,0.,1.,0.))]
        self.assertEqual(cycle_summary(changing_lengths,{})['counter'],0)
        changing_times=[signature(v,travel=1.+i*.01) for i,v in enumerate((0.,1.,0.,1.,0.))]
        self.assertEqual(cycle_summary(changing_times,{})['counter'],0)

    def test_display_limit_preserves_exact_total(self):
        states=[signature(float(i%2)) for i in range(15)]
        result=cycle_summary(states,{})
        self.assertEqual(result['counter'],5);self.assertEqual(result['complete_cycles_total'],7)


class TrialTelemetry(unittest.TestCase):
    def setUp(self):
        self.config,self.grid,self.event=problem((5,5,4))
        self.config['spatial_smoothing'].update(enabled=False,**{'lambda':0.})
        self.state=ResearchState(self.grid,self.config,hypotheses={self.event.id:self.event.reference})
        self.solver=ObservedSolver(FastEikonal(self.grid,self.config['solver']))
        f=self.solver.solve(self.state,self.event.reference.xyz)
        self.event=replace(self.event,observed=self.solver.sample(f,self.event.receivers)+np.array([.01,-.02]))
        self.parameters={s:0. for s in self.event.stations}

    def test_every_voxel_and_station_pair_is_logged(self):
        with TemporaryDirectory() as d,redirect_stdout(io.StringIO()) as console:
            logger=TrialLogger(Path(d),self.event,self.state,self.solver,self.config,7,.01,{'period':2,'counter':1})
            h=Hypothesis(self.event.reference.xyz+np.array([.01,0.,0.]),.003)
            before=fingerprint(self.state);self.solver.begin(h,self.event)
            result=candidate(self.state,self.event,h,self.parameters,{self.event.id:self.event},self.solver,self.config)
            self.solver.end();detail=logger.detail(h,self.parameters,result=result)
            record=logger.emit(detail,h,self.parameters,result.score,True,2,elapsed=.25)
            self.assertEqual(before,fingerprint(self.state))
            ids=set().union(*(set(r.lengths) for r in detail['rays']))
            self.assertEqual({v['voxel_id'] for v in record['voxels']},ids)
            self.assertEqual(len(record['pairs']),1)
            pair=record['pairs'][0]
            self.assertAlmostEqual(pair['T_1']-pair['T_1_obs'],pair['error_1'])
            self.assertAlmostEqual(record['delta_X'],.01)
            self.assertEqual(record['oscillation_counter'],1)
            self.assertEqual(record['execution_time_s'],.25)
            for v in record['voxels']:
                self.assertAlmostEqual(v['a_new']-v['a_old'],v['delta_a'])
                self.assertAlmostEqual(v['V']*v['S'],1.)
                self.assertIn(self.event.id,v['Events'])
            with gzip.open(logger.path,'rt') as stream:stored=json.loads(stream.readline())
            self.assertEqual(stored,record)
            self.assertEqual(console.getvalue().count('\nVOXEL '),len(ids))

    def test_three_stations_use_all_three_pairs(self):
        receiver=np.array([[.4,2.4,1.7]])
        event=replace(self.event,stations=self.event.stations+('S3',),receivers=np.vstack((self.event.receivers,receiver)),
                      observed=np.r_[self.event.observed,.8],weights=np.ones(3))
        p={s:0. for s in event.stations};h=event.reference
        with TemporaryDirectory() as d,redirect_stdout(io.StringIO()):
            logger=TrialLogger(Path(d),event,self.state,self.solver,self.config,1,1.,{})
            self.solver.begin(h,event);r=candidate(self.state,event,h,p,{event.id:event},self.solver,self.config);self.solver.end()
            detail=logger.detail(h,p,result=r);record=logger.emit(detail,h,p,r.score,True,0)
            self.assertEqual(len(record['pairs']),3)
            for pair in record['pairs']:
                for v in record['voxels']:
                    l1=v['lengths_by_station_km'].get(pair['station_1'],0.)
                    ray=next(r for r in detail['rays'] if r.station_id==pair['station_1'])
                    self.assertEqual(l1,ray.lengths.get(v['voxel_id'],0.))

    def test_rejected_trial_preserves_its_real_field_and_outer_counter(self):
        c=deepcopy(self.config);c['processing']['max_geometry_passes']=1
        p={s:(.8 if i else -.9) for i,s in enumerate(self.event.stations)};h=self.event.reference
        with TemporaryDirectory() as d,redirect_stdout(io.StringIO()):
            logger=TrialLogger(Path(d),self.event,self.state,self.solver,c,9,1.,{'period':0,'counter':0})
            self.solver.begin(h,self.event)
            with patch('incremental_eikonal_inversion.engine.a_close',return_value=(False,1.)):
                with self.assertRaises(GeometryNotSettled) as caught:
                    candidate(self.state,self.event,h,p,{self.event.id:self.event},self.solver,c)
            self.solver.end();diagnostics=caught.exception.diagnostics
            detail=logger.detail(h,p,diagnostics=diagnostics)
            record=logger.emit(detail,h,p,diagnostics['score'],False,1,diagnostics=diagnostics)
            self.assertFalse(record['stable']);self.assertEqual(record['oscillation_counter'],0)
            self.assertAlmostEqual(record['event_mse'],diagnostics['mse_s2'])
            self.assertTrue(any(v['delta_a']!=0 for v in record['voxels']))

    def test_real_optuna_emits_each_primary_and_beta_trial(self):
        c=deepcopy(self.config);c['search'].update(trials=3,local_trials=2,no_improvement_patience=3,local_no_improvement_patience=2)
        optuna.logging.set_verbosity(optuna.logging.ERROR)
        with TemporaryDirectory() as d,redirect_stdout(io.StringIO()):
            _,report=optimize(self.state.view(),self.event,{self.event.id:self.event},self.solver,c,Path(d),False,iteration=1)
            with gzip.open(Path(d)/'trial_details.jsonl.gz','rt') as stream:records=[json.loads(line) for line in stream]
            self.assertEqual(len(records),len(report['primary'])+len(report['retries']))
            self.assertEqual(sum(r['phase']=='primary' for r in records),len(report['primary']))
            self.assertTrue(all(r['iteration']==1 and r['oscillation_counter']==0 for r in records))

    def test_logging_does_not_change_optuna_candidates_or_selected_model(self):
        c=deepcopy(self.config);c['search'].update(trials=3,local_trials=2,no_improvement_patience=3,local_no_improvement_patience=2)
        optuna.logging.set_verbosity(optuna.logging.ERROR)
        with TemporaryDirectory() as d,redirect_stdout(io.StringIO()):
            plain=FastEikonal(self.grid,c['solver'])
            _,a=optimize(self.state.view(),self.event,{self.event.id:self.event},plain,c,Path(d)/'plain',False)
            _,b=optimize(self.state.view(),self.event,{self.event.id:self.event},self.solver,c,Path(d)/'logged',False,iteration=1)
            self.assertEqual(a['best'],b['best'])
            for key in ('primary','retries'):
                self.assertEqual(len(a[key]),len(b[key]))
                for first,second in zip(a[key],b[key]):
                    self.assertEqual(first['parameters'],second['parameters'])
                    self.assertEqual(first['spacetime'],second['spacetime'])
                    self.assertEqual(first['convergence_state'],second['convergence_state'])
                    self.assertAlmostEqual(first['score'],second['score'],places=12)

    def test_self_contained_archive_and_immutable_fork(self):
        with TemporaryDirectory() as d,redirect_stdout(io.StringIO()):
            folder=Path(d)/'run';folder.mkdir();meta=dict(history=[{'accepted':False,'event':self.event.id}],
                queue=['later'],next_event=1,reprocessings={})
            with h5py.File(folder/'synthetic_inputs.hd5','w') as h:h.create_dataset('test_input',data=np.arange(4))
            (folder/'dataset_audit.json').write_text('{}')
            archive=IterationArchive(folder,self.config)
            osc=archive.finish(self.state,self.event,meta,self.solver,save_checkpoint,self.grid.reference,.1)
            path=folder/'iterations/iteration_000001.hd5';digest=hashlib.sha256(path.read_bytes()).hexdigest()
            archive.finish(self.state,self.event,meta,self.solver,save_checkpoint,self.grid.reference,.1)
            self.assertEqual(digest,hashlib.sha256(path.read_bytes()).hexdigest())
            with h5py.File(path,'r') as h:
                self.assertEqual(h['model/a'].shape,self.grid.shape)
                self.assertTrue(h.attrs['complete_external_iteration'])
                self.assertIn('grid/centers',h);self.assertIn('rng/python',h)
            output=Path(d)/'restored';restored_path=restore_fork(folder,1,output)
            actual,metadata=restore(restored_path,self.grid,self.config)
            np.testing.assert_array_equal(actual.a,self.state.a)
            self.assertEqual(metadata['queue'],['later'])
            self.assertEqual(digest,hashlib.sha256(path.read_bytes()).hexdigest())
            with self.assertRaises(FileExistsError):restore_fork(folder,1,output)

    def test_completed_snapshot_recovers_missing_index(self):
        with TemporaryDirectory() as d,redirect_stdout(io.StringIO()):
            archive=IterationArchive(Path(d),self.config)
            meta=dict(history=[{'accepted':False,'event':self.event.id}],queue=[],next_event=1)
            archive.finish(self.state,self.event,meta,self.solver,save_checkpoint,self.grid.reference,.1)
            archive.index_path.unlink();(archive.root/'latest.json').unlink()
            recovered=IterationArchive(Path(d),self.config)
            self.assertEqual(len(recovered.index['iterations']),1)
            self.assertEqual(recovered.index['iterations'][0]['event_id'],self.event.id)

    def test_mapping_order_and_rng_are_restorable(self):
        from incremental_eikonal_inversion.state import Ray
        old_python=random.getstate();old_numpy=np.random.get_state()
        try:
            random.seed(123);np.random.seed(123)
            rays={}
            for i in reversed(range(12)):
                r=Ray('E',f'S{i}',.1,np.array([[.2,.3,.2],[.4,.4,.4]]),{0:.2},1.,0.);rays[r.id]=r
            state=ResearchState(self.grid,self.config,rays,{'Z':self.event.reference,'E':self.event.reference})
            event=replace(self.event,id='E')
            with TemporaryDirectory() as d,redirect_stdout(io.StringIO()):
                archive=IterationArchive(Path(d),self.config)
                meta=dict(history=[{'accepted':True,'event':'E'}],queue=[],next_event=1)
                archive.finish(state,event,meta,self.solver,save_checkpoint,self.grid.reference,.1)
                random.random();np.random.rand()
                restored,_=restore(archive.root/'iteration_000001.hd5',self.grid,self.config)
                self.assertEqual(list(restored.rays),list(state.rays))
                self.assertEqual(list(restored.hypotheses),['Z','E'])
                self.assertEqual(random.random(),random.Random(123).random())
                self.assertEqual(np.random.rand(),np.random.RandomState(123).rand())
        finally:
            random.setstate(old_python);np.random.set_state(old_numpy)


if __name__=='__main__':unittest.main()
