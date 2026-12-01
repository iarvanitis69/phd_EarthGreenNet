import yaml
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from earthgreen.control import OptunaStopped, request_stop, stop_requested
from earthgreen.workflow import select_hyperparameters


class CooperativeStopTests(unittest.TestCase):
    def test_request_is_scoped_to_the_current_execution(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            manifest = dict(steps=dict(optuna=dict(status='running', stop_supported=True, execution_id='first')))
            (path/'run.json').write_text(json.dumps(manifest))
            request_stop(path)
            self.assertTrue(stop_requested(path))
            manifest['steps']['optuna']['execution_id'] = 'second'
            (path/'run.json').write_text(json.dumps(manifest))
            self.assertFalse(stop_requested(path))
            manifest['steps']['optuna']['status'] = 'stopped'
            (path/'run.json').write_text(json.dumps(manifest))
            with self.assertRaises(ValueError):
                request_stop(path)

    def test_stop_saves_epoch_and_best_checkpoint_and_starts_no_next_trial(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            (path/'run.json').write_text(json.dumps(dict(steps=dict(optuna=dict(
                status='running', stop_supported=True, execution_id='test')))))
            output = path/'optuna'
            output.mkdir()
            settings = yaml.safe_load((Path(__file__).resolve().parents[1]/'configuration.yaml').read_text())
            settings['device']='cpu'
            profiles = tuple(np.array([value]) for value in (.1,.3,.2))
            grid = (np.array(['0,0,0']), np.zeros((1,3)), np.empty((0,2),dtype=np.int64))
            epochs = []

            def validate(*args):
                epochs.append(len(epochs)+1)
                if len(epochs) == 2:
                    request_stop(path)
                return dict(validation_cross=1.+len(epochs),validation_spatial=0.,validation_prior=0.)

            with patch('earthgreen.workflow.train_epoch',return_value=dict(cross=1.,spatial=0.,prior=0.,total=1.)), \
                    patch('earthgreen.workflow.observation_count',return_value=1), \
                    patch('earthgreen.workflow.evaluate_epoch',return_value=dict(validation_cross=1.,validation_spatial=0.,validation_prior=0.)), \
                    patch('earthgreen.workflow.validate_epoch',side_effect=validate), \
                    patch('earthgreen.workflow.save_curves'), self.assertRaises(OptunaStopped):
                select_hyperparameters(output,{}, {},{},profiles,grid,settings,'cpu',
                    {key:dict(bounds=[.01,100.]) for key in ('lambda1','lambda2')})
            self.assertEqual(epochs,[1,2])
            self.assertEqual(len(list(output.glob('trial_*'))),1)
            final = torch.load(output/'trial_000/checkpoint.pt',weights_only=False)
            best = torch.load(output/'trial_000/best_checkpoint.pt',weights_only=False)
            self.assertEqual(final['epoch'],2)
            self.assertEqual(best['epoch'],1)
            self.assertTrue((output/'trial_000/final_state.npz').is_file())
            self.assertTrue((output/'trials.csv').is_file())
            with sqlite3.connect(output/'study.sqlite3') as db:
                self.assertEqual(db.execute('SELECT state FROM trials').fetchall(),[('RUNNING',)])
                reasons = db.execute("SELECT value_json FROM trial_user_attributes WHERE key='stop_reason'").fetchall()
                self.assertEqual(reasons,[('"user_stop"',)])


if __name__ == '__main__':
    unittest.main()
