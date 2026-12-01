import json
from pathlib import Path
import tempfile
import unittest

from earthgreen.gui import lambda_results, progress_line


class LiveOutputTests(unittest.TestCase):
    def test_epoch_and_early_stopping_format(self):
        line = progress_line(dict(stage='exploration', epoch=3, max_epochs=100,
            frequency_substage=1, low_hz=.5, high_hz=2., cross=.8, full_cross=1.9,
            validation_active_cross=.9, validation_cross=2., total=.81,
            observations=10, full_observations=50))
        for value in ('Epoch 3/100', 'Substage 1 (0.5-2 Hz)', 'cross active=0.8',
                      'cross full=1.9', 'val active=0.9', 'val full=2', 'total=0.81', 'N=10/50'):
            self.assertIn(value, line)
        self.assertIn('early_stopping',progress_line(dict(stage='trial',status='early_stopping',epoch=70,patience=50)))

    def test_worker_progress_keeps_console_and_does_not_capture_other_threads(self):
        import io
        import threading
        from contextlib import redirect_stdout
        from earthgreen.workflow import log, progress_sink
        events=[];console=io.StringIO()
        with redirect_stdout(console):
            with progress_sink(events.append):
                log('pilot',epoch=1)
                worker=threading.Thread(target=lambda:log('unrelated',epoch=2))
                worker.start();worker.join()
            log('outside',epoch=3)
        self.assertEqual(events,[dict(stage='pilot',epoch=1)])
        self.assertEqual([json.loads(line)['stage'] for line in console.getvalue().splitlines()],
                         ['pilot','unrelated','outside'])


class LambdaResultsTests(unittest.TestCase):
    def test_completed_results_and_stale_results(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root/'pilot_training').mkdir()
            (root/'optuna').mkdir()
            (root/'pilot_training/search_ranges.json').write_text(json.dumps({
                'lambda1': {'bounds': [0.01, 100.]}, 'lambda2': {'bounds': [0.001, 10.]}}))
            (root/'optuna/best.json').write_text(json.dumps(dict(
                lambda1=2.5, lambda2=0.15, best_trial=3, best_epoch=80, best_validation_cross=.42)))
            statuses = {key: dict(valid=True, status='complete') for key in ('pilot', 'optuna')}
            result = lambda_results(root, statuses)
            self.assertIn('lambda1: [0.01, 100]', result['pilot'])
            self.assertIn('lambda2: [0.001, 10]', result['pilot'])
            self.assertIn('lambda1: 2.5    lambda2: 0.15', result['optuna'])
            self.assertIn('Epoch: 80', result['optuna'])
            statuses['optuna'] = dict(valid=False, status='stale')
            self.assertEqual(lambda_results(root, statuses)['optuna'], 'Not available (stale).')
            self.assertIn('lambda1:', lambda_results(root, statuses)['pilot'])

    def test_pending_and_unreadable_results(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            statuses = {key: dict(valid=False, status='pending') for key in ('pilot', 'optuna')}
            self.assertTrue(all('pending' in value for value in lambda_results(root, statuses).values()))
            statuses['pilot'] = dict(valid=True, status='complete')
            self.assertIn('Cannot read', lambda_results(root, statuses)['pilot'])


if __name__ == '__main__':
    unittest.main()
