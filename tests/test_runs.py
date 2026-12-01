import json
from datetime import datetime
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

import h5py
import numpy as np
import torch
import yaml

from earthgreen.runs import TrainingRun, create_run, discover_preprocessing, training_runs


def preprocessing(root, name='2026-12-01_10-30-00'):
    folder = root/name
    folder.mkdir()
    with h5py.File(folder/'tensor_data.hd5','w') as f:
        f.attrs['format']='earthgreen_phase_only_inputs_v1'
        for event in ('a','b','c'):
            g=f.create_group('events/'+event)
            for name in ('A','B'):
                s=g.create_group(name)
                s['voxel_id']=np.array([[0,0,0]])
                s['voxel_depth_km']=[.5];s['Lk']=[1.]
            pair=g.create_group('station_pairs/A__B')
            pair['common_accepted_freqs_of_pair']=[1.]
            pair['D_phase1']=np.array([1.+0j]);pair['D_phase2']=np.array([1.+0j])
        for key,event in [('training_set','a'),('validation_set','b'),('test_set','c'),('pilot_training_set','a')]:
            f.create_group(key)[event]=f['events/'+event]
    (folder/'config.yaml').write_text(yaml.safe_dump(dict(k=1,velocity_model=dict(depth_bin_edges_km=[0,2],Vp=[5]),
        STUDY_AREA=dict(corners=dict(bottom_SW=dict(local=[0,0,0],geo=[0,0,1]),
                                    top_SW=dict(local=[0,0,1],geo=[0,0,0]),top_NE=dict(local=[4,4,1],geo=[0,0,0]))))))
    return folder


def fake_runner(input_file, output, settings, velocity, *, stage, managed):
    assert managed
    if stage=='exploration':
        (output/'datasets.json').write_text('{}')
        directory=output/'pilot_training';directory.mkdir()
        (directory/'search_ranges.json').write_text(json.dumps({key:dict(bounds=[.01,100.]) for key in ('lambda1','lambda2')}))
    elif stage=='optuna':
        directory=output/'optuna';directory.mkdir()
        db=sqlite3.connect(directory/'study.sqlite3')
        db.execute('CREATE TABLE trials (state TEXT)');db.execute("INSERT INTO trials VALUES ('COMPLETE')");db.commit();db.close()
        (directory/'trials.csv').write_text('trial,state\n0,COMPLETE\n')
        (directory/'best.json').write_text(json.dumps(dict(best_trial=0,best_epoch=1,lambda1=1.,lambda2=.1,best_validation_cross=.5)))
        directory=directory/'trial_000';directory.mkdir()
    elif stage=='final':
        directory=output/'training';directory.mkdir()
    elif stage=='validation':
        directory=output/'validation/final';directory.mkdir(parents=True)
        (directory/'validation.json').write_text(json.dumps(dict(samples=1,cross_mean=.5)))
        np.savez(directory/'validation_state.npz',a=[0.],slowness_s_per_km=[.2])
        return
    elif stage=='test':
        directory=output/'test';directory.mkdir()
        (directory/'test.json').write_text(json.dumps(dict(samples=1,cross_mean=.5)))
        np.savez(directory/'test_state.npz',a=[0.],slowness_s_per_km=[.2])
        return
    torch.save(dict(model=dict(a=torch.zeros(1)),epoch=1), directory/('best_checkpoint.pt' if stage=='optuna' else 'checkpoint.pt'))
    np.savez(directory/'final_state.npz',a=[0.],slowness_s_per_km=[.2])
    (directory/'history.jsonl').write_text(json.dumps(dict(epoch=1,validation_cross=.5))+'\n')


class RunManagementTests(unittest.TestCase):
    def setUp(self):
        temp=tempfile.TemporaryDirectory();self.addCleanup(temp.cleanup)
        self.root=Path(temp.name);self.pre=preprocessing(self.root)
        self.template=self.root/'template.yaml'
        value=yaml.safe_load((Path(__file__).resolve().parents[1]/'configuration.yaml').read_text())
        value['device']='cpu'
        self.template.write_text(yaml.safe_dump(value))
        self.path=create_run(self.pre,self.template,now=datetime(2026,12,1,14,0,0))

    def test_discovery_creation_and_same_run_continuation(self):
        invalid=self.root/'2026_12_01_11:00:00';invalid.mkdir()
        (invalid/'tensor_data.hd5').write_text('broken HDF5')
        self.assertEqual(discover_preprocessing(self.root),[self.pre])
        self.assertEqual(self.path,self.pre/'output/NN_2026-12-01_14-00-00')
        self.assertEqual(training_runs(self.pre),[self.path])
        self.assertFalse(list(self.path.rglob('*.hd5')))
        with self.assertRaises(FileExistsError):create_run(self.pre,self.template,now=datetime(2026,12,1,14,0,0))
        self.template.write_text('{}')
        run=TrainingRun(self.path)
        self.assertIn('adam',run.settings) # Uses saved settings, never the changed template.
        for step in ('pilot','optuna','training','validation','test'):
            TrainingRun(self.path).execute(step,runner=fake_runner)
        self.assertEqual(training_runs(self.pre),[self.path])
        self.assertTrue(all(v['valid'] for v in TrainingRun(self.path).statuses().values()))
        self.assertTrue((self.path/'validation/optuna/trial_000.json').is_file())

    def test_dependency_rejection_corruption_and_rerun_invalidation(self):
        run=TrainingRun(self.path)
        with self.assertRaisesRegex(ValueError,'prerequisite'):run.execute('test',runner=fake_runner)
        for step in ('pilot','optuna','training','validation','test'):run.execute(step,runner=fake_runner)
        with self.assertRaisesRegex(ValueError,'rerun'):run.execute('pilot',runner=fake_runner)
        (self.path/'pilot_training/checkpoint.pt').write_bytes(b'corrupted')
        self.assertFalse(any(v['valid'] for v in run.statuses().values()))
        run.execute('pilot',rerun=True,runner=fake_runner)
        status=run.statuses()
        self.assertTrue(status['pilot']['valid'])
        self.assertFalse(status['optuna']['valid'])
        self.assertFalse(status['test']['runnable'])
        self.assertTrue(list((self.path/'invalidated').rglob('training/checkpoint.pt')))
        self.assertFalse((self.path/'test').exists())

    def test_config_change_invalidates_and_failed_stage_never_unlocks_test(self):
        run=TrainingRun(self.path);run.execute('pilot',runner=fake_runner)
        cfg=dict(run.settings);cfg['seed']=123
        run.save_configuration(json.dumps(cfg))
        self.assertFalse(run.statuses()['pilot']['valid'])
        with self.assertRaisesRegex(ValueError,'prerequisite'):run.execute('optuna',runner=fake_runner)
        def fail(*args,**kwargs):raise RuntimeError('interrupted')
        with self.assertRaisesRegex(RuntimeError,'interrupted'):run.execute('pilot',rerun=True,runner=fail)
        self.assertEqual(run.statuses()['pilot']['status'],'failed')
        self.assertFalse(run.statuses()['test']['runnable'])

    def test_missing_outputs_cannot_mark_stage_complete(self):
        run=TrainingRun(self.path)
        with self.assertRaisesRegex(ValueError,'required result'):
            run.execute('pilot',runner=lambda *a,**k:None)
        self.assertFalse(run.statuses()['optuna']['runnable'])

    def test_user_stop_preserves_results_and_does_not_unlock_training(self):
        from earthgreen.control import OptunaStopped, request_stop, stop_requested
        run = TrainingRun(self.path)
        run.execute('pilot', runner=fake_runner)

        def stop(*args, **kwargs):
            fake_runner(*args, **kwargs)
            request_stop(self.path)
            self.assertTrue(stop_requested(self.path))
            raise OptunaStopped('Stopped for test')

        self.assertEqual(run.execute('optuna',runner=stop),'stopped')
        self.assertEqual(run.statuses()['optuna']['status'],'stopped')
        self.assertFalse(run.statuses()['training']['runnable'])
        self.assertTrue((self.path/'optuna/trial_000/best_checkpoint.pt').is_file())
        self.assertTrue((self.path/'datasets.json').is_file())
        run.execute('optuna',rerun=True,runner=fake_runner)
        self.assertTrue(run.statuses()['optuna']['valid'])
        self.assertTrue(list((self.path/'invalidated').rglob('optuna/trial_000/best_checkpoint.pt')))

    def test_resume_reuses_directory_rejects_changes_and_is_noop_after_completion(self):
        from earthgreen.control import OptunaStopped
        run = TrainingRun(self.path)
        run.execute('pilot', runner=fake_runner)

        def pause(*args, **kwargs):
            fake_runner(*args, **kwargs)
            (self.path/'optuna/sampler.pkl').write_bytes(b'test sampler')
            raise OptunaStopped('Stopped for resume test')

        run.execute('optuna',runner=pause)
        self.assertTrue(run.can_resume())
        original = (self.path/'optuna/trial_000/best_checkpoint.pt').read_bytes()
        calls = []

        def resume_runner(*args, **kwargs):
            calls.append(kwargs)

        run.execute('optuna',resume=True,runner=resume_runner)
        self.assertEqual(len(calls),1)
        self.assertTrue(calls[0]['resume'])
        self.assertEqual(original,(self.path/'optuna/trial_000/best_checkpoint.pt').read_bytes())
        self.assertFalse((self.path/'invalidated').exists())
        self.assertEqual(run.execute('optuna',resume=True,runner=resume_runner),'complete')
        self.assertEqual(len(calls),1)
        run.execute('optuna',rerun=True,runner=pause)
        (self.path/'optuna/trial_000/best_checkpoint.pt').write_bytes(b'changed')
        self.assertFalse(run.can_resume())
        with self.assertRaisesRegex(ValueError,'compatible stopped'):
            run.execute('optuna',resume=True,runner=resume_runner)

    def test_exclusive_run_lock(self):
        first=TrainingRun(self.path);second=TrainingRun(self.path)
        with first.lock():
            with self.assertRaisesRegex(ValueError,'already running'):
                second.execute('pilot',runner=fake_runner)

    def test_managed_workflow_layout_without_optimizer_updates(self):
        from earthgreen.model import EarthGreenNet
        from earthgreen.workflow import save_state

        def fit_without_training(stage, folder, train, tensors, profiles, grid,
                                 settings, device, epochs, weights, **kwargs):
            folder.mkdir()
            model = EarthGreenNet(*profiles, grid[2], reference_centered=True)
            checkpoint = dict(model=model.state_dict(), epoch=1)
            torch.save(checkpoint, folder/'checkpoint.pt')
            save_state(folder/'final_state.npz', model, grid[0], grid[1])
            row = dict(epoch=1, cross=1., spatial=0., prior=0.)
            if kwargs.get('validation') is not None:
                row['validation_cross'] = 1.
                torch.save(checkpoint, folder/'best_checkpoint.pt')
            (folder/'history.jsonl').write_text(json.dumps(row)+'\n')
            return model, [row], 1, 1.

        run = TrainingRun(self.path)
        config = dict(run.settings)
        config['optuna'] = dict(config['optuna'], trials=1)
        run.save_configuration(json.dumps(config))
        with patch('earthgreen.workflow.fit', side_effect=fit_without_training), patch(
                'earthgreen.workflow.train_epoch', side_effect=AssertionError('No training allowed')):
            for step in ('pilot', 'optuna', 'training', 'validation', 'test'):
                TrainingRun(self.path).execute(step)
        self.assertTrue(all(s['valid'] for s in TrainingRun(self.path).statuses().values()))
        for directory in ('pilot_training','optuna','training','validation','test'):
            self.assertTrue((self.path/directory).is_dir())
        self.assertFalse((self.path/'final').exists())
        self.assertFalse((self.path/'exploration').exists())
        self.assertTrue((self.path/'datasets.json').is_file())
        self.assertFalse(list(self.path.rglob('*frequenc*.json')))
        self.assertFalse(list(self.path.rglob('used_freqs*.json')))


if __name__=='__main__':unittest.main()
