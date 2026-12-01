import yaml
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import numpy as np
import torch

from earthgreen.data import Ray
from earthgreen.model import EarthGreenNet
from earthgreen.strategy import default_strategy, frequency_plan, select_band, observation_count, strategy_config
from earthgreen.workflow import fit, evaluate_epoch, train_epoch, select_hyperparameters


def fixture():
    freqs=np.array([.4,.5,1.,2.,3.,7.,15.,25.,30.,31.])
    rays=[Ray('train',station,np.array([0]),np.array([length]),freqs.copy(),
              np.exp(1j*freqs*phase),np.ones(len(freqs),dtype=bool),None,'L')
          for station,length,phase in [('A',2.,.3),('B',1.,-.1)]]
    index=torch.arange(len(freqs))
    groups={'train':[(rays[0],rays[1],index,index)]}
    tensors={id(ray):tuple(torch.from_numpy(a) for a in (ray.indices,ray.lengths,ray.frequencies,ray.phase)) for ray in rays}
    profiles=tuple(np.array([value]) for value in (.1,.3,.2))
    grid=(np.array(['0,0,0']),np.zeros((1,3)),np.empty((0,2),dtype=np.int64))
    settings=yaml.safe_load((Path(__file__).resolve().parents[1]/'configuration.yaml').read_text())
    settings['device']='cpu'
    settings['training_strategy']=default_strategy();settings['training_strategy']['name']='frequency_continuation'
    for row in settings['training_strategy']['stages']:row.update(epochs=2,pilot_epochs=1)
    settings['optuna'].update(epochs=10,trials=1,early_stopping_patience=50)
    return groups,tensors,profiles,grid,settings


class FrequencyContinuationTests(unittest.TestCase):
    def test_schedule_validation_and_actual_accepted_observations(self):
        groups,_,_,_,settings=fixture()
        original=groups['train'][0][2].clone()
        self.assertEqual(observation_count(select_band(groups,.5,2)),3)
        self.assertEqual(observation_count(select_band(groups,.5,30)),8)
        torch.testing.assert_close(original,groups['train'][0][2])
        self.assertEqual([x['start'] for x in frequency_plan(settings,'fit',10)],[1,3,5,7,9])
        self.assertEqual(frequency_plan(settings,'fit',9)[-1]['epochs'],1)
        with self.assertRaises(ValueError):frequency_plan(settings,'fit',8)
        settings['training_strategy']['stages'][1]['high_hz']=1.
        with self.assertRaises(ValueError):strategy_config(settings)

    def test_same_parameters_and_optimizer_continue_across_bands_and_losses_use_counts(self):
        groups,tensors,profiles,grid,settings=fixture()
        model=EarthGreenNet(*profiles,grid[2],reference_centered=True)
        optimizer=torch.optim.Adam(model.parameters(),**settings['adam'])
        scheduler=torch.optim.lr_scheduler.StepLR(optimizer,**settings['scheduler'])
        expected=[]
        for row in frequency_plan(settings,'fit',10):
            active=select_band(groups,row['low_hz'],row['high_hz'])
            for _ in range(row['epochs']):
                train_epoch(model,optimizer,active,tensors,1.,.1,prior_indices=torch.tensor([0]));scheduler.step()
                expected.append((evaluate_epoch(model,active,tensors,torch.tensor([0]))['validation_cross'],
                                 evaluate_epoch(model,select_band(groups,.5,30),tensors,torch.tensor([0]))['validation_cross']))
        with tempfile.TemporaryDirectory() as directory, patch('earthgreen.workflow.save_curves'):
            actual,history,_,_=fit('final_training',Path(directory)/'fit',groups,tensors,profiles,grid,settings,'cpu',10,(1.,.1),validation=groups,select_best=False)
            torch.testing.assert_close(actual.a,model.a,rtol=0,atol=0)
            cp=torch.load(Path(directory)/'fit/checkpoint.pt',weights_only=False)
            self.assertEqual(cp['optimizer']['state'][0]['step'],10)
            self.assertEqual(cp['frequency_substage'],5)
            self.assertEqual(cp['substage_epoch'],2)
            self.assertEqual([r['observations'] for r in history],[3,3,4,4,5,5,6,6,8,8])
            for record,(active,full) in zip(history,expected):
                self.assertAlmostEqual(record['cross'],active,places=14)
                self.assertAlmostEqual(record['full_cross'],full,places=14)
                self.assertEqual(record['validation_observations'],record['observations'])
                self.assertEqual(record['validation_full_observations'],8)
                self.assertAlmostEqual(record['validation_active_cross'],active,places=14)
                self.assertAlmostEqual(record['validation_cross'],full,places=14)
                self.assertAlmostEqual(record['total'],active+record['spatial']+.1*record['prior'],places=14)

    def test_stop_resume_before_and_after_transitions_matches_uninterrupted(self):
        groups,tensors,profiles,grid,settings=fixture()
        with tempfile.TemporaryDirectory() as directory, patch('earthgreen.workflow.save_curves'):
            root=Path(directory);trial=MagicMock(number=0)
            full,expected,_,_=fit('trial',root/'full',groups,tensors,profiles,grid,settings,'cpu',10,(1.,.1),validation=groups,trial=trial)
            folder=root/'paused'
            def pause_at(epoch):
                return lambda _:torch.load(folder/'checkpoint.pt',weights_only=False)['epoch']==epoch
            with patch('earthgreen.workflow.stop_requested',side_effect=pause_at(2)):
                fit('trial',folder,groups,tensors,profiles,grid,settings,'cpu',10,(1.,.1),validation=groups,trial=trial)
            self.assertFalse((folder/'best_checkpoint.pt').exists())
            with patch('earthgreen.workflow.stop_requested',side_effect=pause_at(7)):
                fit('trial',folder,groups,tensors,profiles,grid,settings,'cpu',10,(1.,.1),validation=groups,trial=trial,resume=True)
            actual,history,best,_=fit('trial',folder,groups,tensors,profiles,grid,settings,'cpu',10,(1.,.1),validation=groups,trial=trial,resume=True)
            self.assertEqual(expected,history)
            torch.testing.assert_close(full.a,actual.a,rtol=0,atol=0)
            self.assertGreaterEqual(best,9)

    def test_early_stopping_and_checkpoint_selection_only_in_final_substage(self):
        groups,tensors,profiles,grid,settings=fixture()
        settings['training_strategy']['stages'][-1]['epochs']=8
        settings['optuna']['early_stopping_patience']=2
        scores=iter([.1]*8+[2.,2.,2.])
        def validation(*args):return dict(validation_cross=next(scores),validation_spatial=0.,validation_prior=0.)
        with tempfile.TemporaryDirectory() as directory, patch('earthgreen.workflow.save_curves'), patch('earthgreen.workflow.validate_epoch',side_effect=validation):
            _,history,best,score=fit('trial',Path(directory)/'fit',groups,tensors,profiles,grid,settings,'cpu',16,(0.,0.),validation=groups,trial=MagicMock(number=0))
        self.assertEqual((len(history),best,score),(11,9,2.))
        self.assertEqual(history[-1]['epochs_without_improvement'],2)

    def test_independent_optuna_trials_each_reach_full_band(self):
        groups,tensors,profiles,grid,settings=fixture()
        for row in settings['training_strategy']['stages']:row['epochs']=1
        with tempfile.TemporaryDirectory() as directory, patch('earthgreen.workflow.save_curves'):
            output=Path(directory)
            best=select_hyperparameters(output,groups,groups,tensors,profiles,grid,settings,'cpu',
                {key:dict(bounds=[.01,1.]) for key in ('lambda1','lambda2')})
            self.assertEqual(best.user_attrs['best_epoch'],5)
            for number in (0,1):
                folder=output/f'trial_{number:03d}'
                rows=[json.loads(line) for line in (folder/'history.jsonl').read_text().splitlines()]
                self.assertEqual([row['frequency_substage'] for row in rows],[1,2,3,4,5])
                with np.load(folder/'initial_state.npz') as data:np.testing.assert_array_equal(data['a'],[0.])

    def test_equal_budget_comparison_and_test_gate(self):
        from datetime import datetime
        from test_runs import preprocessing
        from earthgreen.runs import TrainingRun,create_run
        from earthgreen.configuration import write_settings,read_settings
        from earthgreen.comparison import compare
        _,_,_,_,settings=fixture()
        for row in settings['training_strategy']['stages']:row['epochs']=1
        with tempfile.TemporaryDirectory() as directory, patch('earthgreen.workflow.save_curves'):
            root=Path(directory);pre=preprocessing(root);template=root/'template.yaml'
            import yaml
            template.write_text(yaml.safe_dump(settings))
            path=create_run(pre,template,now=datetime(2026,12,1,14,0,0));run=TrainingRun(path)
            self.assertEqual(read_settings(path),run.settings)
            with self.assertRaisesRegex(ValueError,'Test requires'):compare(run,(1.,.1),include_test=True)
            output=compare(run,(1.,.1))
            rows=json.loads((output/'comparison.json').read_text())
            self.assertEqual([row['epochs'] for row in rows],[5,5])
            self.assertTrue(all('test_full_cross' not in row for row in rows))
            self.assertFalse(list(output.rglob('test.json')))
            self.assertEqual(json.loads((path/'run.json').read_text())['steps'],{})
            self.assertEqual(len(list(output.glob('*/configuration.yaml'))),2)

    def test_managed_continuation_workflow_preserves_holdouts_and_validation_rerun(self):
        from datetime import datetime
        from test_runs import preprocessing
        from earthgreen.runs import TrainingRun,create_run,STEPS
        from earthgreen.comparison import compare
        import yaml
        _,_,_,_,settings=fixture()
        for row in settings['training_strategy']['stages']:row.update(epochs=1,pilot_epochs=1)
        with tempfile.TemporaryDirectory() as directory, patch('earthgreen.workflow.save_curves'):
            root=Path(directory);pre=preprocessing(root);template=root/'template.yaml'
            template.write_text(yaml.safe_dump(settings))
            path=create_run(pre,template,now=datetime(2026,12,1,14,0,0))
            for step in STEPS:TrainingRun(path).execute(step)
            self.assertTrue(all(item['valid'] for item in TrainingRun(path).statuses().values()))
            final=torch.load(path/'training/checkpoint.pt',weights_only=False)
            self.assertEqual(final['training_events'],['a'])
            self.assertEqual(final['validation_events'],['b'])
            self.assertEqual(final['frequency_substage'],5)
            manifest=json.loads((path/'datasets.json').read_text())
            self.assertEqual(manifest['final_training'],['a'])
            self.assertEqual(json.loads((path/'test/test.json').read_text())['event_ids'],['c'])
            run=TrainingRun(path);before=run.manifest['steps']['optuna']['files']
            run.execute('validation',rerun=True)
            self.assertTrue(run.statuses()['optuna']['valid'])
            self.assertTrue(run.statuses()['training']['valid'])
            self.assertFalse(run.statuses()['test']['valid'])
            self.assertEqual(before,run.manifest['steps']['optuna']['files'])
            best=json.loads((path/'optuna/best.json').read_text())
            output=compare(run,(best['lambda1'],best['lambda2']),include_test=True)
            for row in json.loads((output/'comparison.json').read_text()):
                self.assertIn('test_full_cross',row)

    def test_empty_active_band_rejected_before_outputs_created(self):
        groups,tensors,profiles,grid,settings=fixture()
        settings['training_strategy']['stages'][0].update(low_hz=.6,high_hz=.7)
        with tempfile.TemporaryDirectory() as directory:
            folder=Path(directory)/'fit'
            with self.assertRaisesRegex(ValueError,'no valid training'):
                fit('trial',folder,groups,tensors,profiles,grid,settings,'cpu',10,(0.,0.))
            self.assertFalse(folder.exists())


if __name__=='__main__':unittest.main()
