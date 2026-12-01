import yaml
import json
from pathlib import Path
import random
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import numpy as np
import optuna
import torch

from earthgreen.control import OptunaStopped, request_stop
from earthgreen.data import load_rays
from earthgreen.workflow import fit, prepare_observations, select_hyperparameters
from test_workflow import write_input


class ResumeTests(unittest.TestCase):
    def test_resume_keeps_early_stopping_counter(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            folder = path/'optuna/trial_000'
            folder.parent.mkdir()
            settings = yaml.safe_load((Path(__file__).resolve().parents[1]/'configuration.yaml').read_text())
            settings['device']='cpu'
            settings['optuna']['early_stopping_patience'] = 3
            profile = tuple(np.array([value]) for value in (.1,.3,.2))
            grid = (np.array(['0,0,0']), np.zeros((1,3)), np.empty((0,2),dtype=np.int64))
            validations = []

            def validate(*args):
                validations.append(1)
                if len(validations) == 2:
                    request_stop(path)
                return dict(validation_cross=1. if len(validations)==1 else 2.,
                            validation_spatial=0.,validation_prior=0.)

            def execution(identity):
                (path/'run.json').write_text(json.dumps(dict(steps=dict(optuna=dict(
                    status='running',execution_id=identity,stop_supported=True)))))

            with patch('earthgreen.workflow.train_epoch',side_effect=lambda *a,**kw:dict(cross=1.,spatial=0.,prior=0.,total=1.)), \
                    patch('earthgreen.workflow.validate_epoch',side_effect=validate), patch('earthgreen.workflow.select_band',side_effect=lambda g,*a:g), patch('earthgreen.workflow.observation_count',return_value=1), patch('earthgreen.workflow.evaluate_epoch',return_value=dict(validation_cross=1.,validation_spatial=0.,validation_prior=0.)), patch('earthgreen.workflow.save_curves'):
                execution('one')
                fit('test',folder,{}, {},profile,grid,settings,'cpu',10,(0.,0.),validation={},trial=MagicMock(number=0))
                execution('two')
                _, history, epoch, score = fit('test',folder,{}, {},profile,grid,settings,'cpu',10,(0.,0.),
                                               validation={},trial=MagicMock(number=0),resume=True)
            self.assertEqual(len(history),4)  # Best at 1 + patience 3, not 3 more after Resume.
            self.assertEqual((epoch,score),(1,1.))
            self.assertEqual([row['epoch'] for row in history],[1,2,3,4])

    def test_two_stop_resume_cycles_match_uninterrupted_training_and_sampler(self):
        from earthgreen.workflow import train_epoch, validate_epoch
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root/'input.hd5'
            write_input(source, dict(training=['train'],validation=['valid'],test=['held_out']))
            rays, ids, xyz, edges = load_rays(source,event_ids=['train','valid'])
            groups, tensors = prepare_observations(rays,['train','valid'],'cpu')
            profiles = tuple(np.full(len(ids),value) for value in (.1,.3,.2))
            settings = yaml.safe_load((Path(__file__).resolve().parents[1]/'configuration.yaml').read_text())
            settings['device']='cpu'
            settings['optuna'].update(trials=2,epochs=8,early_stopping_patience=50)
            settings['scheduler'].update(step_size=2,gamma=.5)
            ranges = {key:dict(bounds=[.01,100.]) for key in ('lambda1','lambda2')}
            uninterrupted = root/'full/optuna'
            paused = root/'paused/optuna'
            uninterrupted.mkdir(parents=True)
            paused.mkdir(parents=True)

            def train_with_rng_probe(*args, **kwargs):
                row = train_epoch(*args, **kwargs)
                row['rng_probe'] = random.random()+float(np.random.rand())+float(torch.rand(()))
                return row

            def select(output, **kwargs):
                return select_hyperparameters(output,{'train':groups['train']},{'valid':groups['valid']},
                    tensors,profiles,(ids,xyz,edges),settings,'cpu',ranges,**kwargs)

            def execution(identity):
                (paused.parent/'run.json').write_text(json.dumps(dict(steps=dict(optuna=dict(
                    status='running',execution_id=identity,stop_supported=True)))))

            validation_calls = []

            def validate_and_pause(*args):
                result = validate_epoch(*args)
                validation_calls.append(1)
                if len(validation_calls) in (3,10):
                    request_stop(paused.parent)
                return result

            with patch('earthgreen.workflow.train_epoch',side_effect=train_with_rng_probe), \
                    patch('earthgreen.workflow.save_curves'):
                full_best = select(uninterrupted)
                execution('one')
                with patch('earthgreen.workflow.validate_epoch',side_effect=validate_and_pause), self.assertRaises(OptunaStopped):
                    select(paused)
                cp = torch.load(paused/'trial_000/checkpoint.pt',weights_only=False)
                self.assertEqual(cp['epoch'],3)
                initial = (paused/'trial_000/initial_state.npz').read_bytes()
                execution('two')
                with patch('earthgreen.workflow.validate_epoch',side_effect=validate_and_pause), self.assertRaises(OptunaStopped):
                    select(paused,resume=True)
                completed = {p.name:p.read_bytes() for p in (paused/'trial_000').iterdir()}
                self.assertEqual(torch.load(paused/'trial_001/checkpoint.pt',weights_only=False)['epoch'],2)
                execution('three')
                resumed_best = select(paused,resume=True)
            self.assertEqual((full_best.number, full_best.value),(resumed_best.number,resumed_best.value))
            self.assertEqual(initial,(paused/'trial_000/initial_state.npz').read_bytes())
            self.assertEqual(completed,{p.name:p.read_bytes() for p in (paused/'trial_000').iterdir()})
            for number in (0,1,2):
                full = uninterrupted/f'trial_{number:03d}'
                resumed = paused/f'trial_{number:03d}'
                self.assertEqual((full/'history.jsonl').read_text(),(resumed/'history.jsonl').read_text())
                a = torch.load(full/'checkpoint.pt',weights_only=False)
                b = torch.load(resumed/'checkpoint.pt',weights_only=False)
                torch.testing.assert_close(a['model']['a'],b['model']['a'],rtol=0,atol=0)
                self.assertEqual(a['scheduler'],b['scheduler'])
                self.assertEqual(a['epochs_without_improvement'],b['epochs_without_improvement'])
                for values in a['optimizer']['state']:
                    for key in a['optimizer']['state'][values]:
                        torch.testing.assert_close(a['optimizer']['state'][values][key],b['optimizer']['state'][values][key],rtol=0,atol=0)
            study = optuna.load_study(study_name='earthgreen_workflow',storage='sqlite:///'+str(paused/'study.sqlite3'))
            self.assertEqual([(t.number,t.state.name) for t in study.trials],[(0,'COMPLETE'),(1,'COMPLETE'),(2,'COMPLETE')])
            full_study = optuna.load_study(study_name='earthgreen_workflow',storage='sqlite:///'+str(uninterrupted/'study.sqlite3'))
            self.assertEqual(study.trials[1].params,full_study.trials[1].params)
            self.assertEqual(study.trials[2].params,full_study.trials[2].params)


if __name__ == '__main__':
    unittest.main()
