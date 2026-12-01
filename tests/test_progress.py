import json
from pathlib import Path
import sqlite3
import tempfile
import unittest

from earthgreen.progress import optuna_progress


class OptunaProgressTests(unittest.TestCase):
    def test_running_completed_and_interrupted_trials_with_partial_history(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            folder = path/'optuna'
            folder.mkdir()
            settings = dict(optuna=dict(trials=20, epochs=400, early_stopping_patience=50))
            (path/'run.json').write_text(json.dumps(dict(steps=dict(optuna=dict(status='running')))))
            with sqlite3.connect(folder/'study.sqlite3') as db:
                db.execute('CREATE TABLE trials(trial_id INTEGER, number INTEGER, state TEXT)')
                db.execute('CREATE TABLE trial_user_attributes(trial_id INTEGER, key TEXT, value_json TEXT)')
                db.executemany('INSERT INTO trials VALUES(?,?,?)', [(1,0,'COMPLETE'),(2,1,'RUNNING')])
                db.execute("INSERT INTO trial_user_attributes VALUES(1,'baseline','true')")
            for number, rows in ((0,[(1,1.),(51,1.1)]), (1,[(1,1.2),(2,.9),(3,1.)])):
                trial = folder/f'trial_{number:03d}'
                trial.mkdir()
                (trial/'history.jsonl').write_text(''.join(json.dumps(dict(epoch=e,validation_cross=v))+'\n'
                    for e,v in rows)+'{"epoch":')
            before = {p:p.read_bytes() for p in path.rglob('*') if p.is_file()}
            result = optuna_progress(path,settings)
            self.assertEqual((result['completed'],result['total']),(1,21))
            self.assertEqual(result['trials'][0]['stop'],'Early stopping')
            self.assertTrue(result['trials'][0]['baseline'])
            current = result['trials'][1]
            self.assertEqual((current['epoch'],current['best_epoch'],current['waiting']),(3,2,1))
            self.assertEqual(current['validation_cross'],1.)
            self.assertEqual(current['stop'],'Running')
            self.assertEqual(before,{p:p.read_bytes() for p in before})
            (path/'run.json').write_text(json.dumps(dict(steps=dict(optuna=dict(status='failed')))))
            self.assertEqual(optuna_progress(path,settings)['trials'][1]['stop'],'Interrupted')

    def test_no_study_and_database_being_created(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            settings = dict(optuna=dict(trials=1,epochs=400,early_stopping_patience=50))
            self.assertEqual(optuna_progress(path,settings)['trials'],[])
            (path/'optuna').mkdir()
            with sqlite3.connect(path/'optuna/study.sqlite3'):
                pass
            self.assertEqual(optuna_progress(path,settings)['message'],'Waiting for study data...')


if __name__ == '__main__':
    unittest.main()
