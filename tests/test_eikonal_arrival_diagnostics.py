"""Lightweight diagnostic math and idle-guard checks; no Eikonal solves."""
import fcntl
from pathlib import Path
import tempfile
import unittest

import numpy as np

from diagnostics.eikonal_arrival_diagnostics import (residual_statistics, feasibility_report,
                                                    idle_guard, spatial_sample, utc)
from diagnostics.eikonal_all_pair_feasibility import loss_partition


class DiagnosticTests(unittest.TestCase):
    def test_removed_pairs_preserve_loss_decomposition_and_renormalize(self):
        residuals=[np.array([1.,3.]),np.array([4.])]
        masks=[np.array([False,True]),np.array([True])]
        result=loss_partition(residuals,masks,'events')
        self.assertAlmostEqual(result['original_MSE_s2'],10.5)
        self.assertAlmostEqual(result['violating_contribution_s2'],10.25)
        self.assertAlmostEqual(result['compatible_contribution_original_denominators_s2'],.25)
        self.assertAlmostEqual(result['filtered_MSE_s2'],1.)
        self.assertEqual(result['events_with_all_pairs_removed'],1)
        pair_result=loss_partition(residuals,masks,'pairs')
        self.assertAlmostEqual(pair_result['original_MSE_s2'],26/3)
        self.assertAlmostEqual(pair_result['violating_contribution_s2'],25/3)

    def test_all_removed_is_undefined_not_zero_loss(self):
        result=loss_partition([np.array([3.])],[np.array([True])],'events')
        self.assertIsNone(result['filtered_MSE_s2'])
        self.assertEqual(result['retained_events'],0)

    def test_equal_event_mse_is_distinct_from_pair_mean_and_sum(self):
        report=residual_statistics([np.array([1.,-1.]),np.array([3.])],'events')
        self.assertAlmostEqual(report['MSE_s2'],5.)
        self.assertAlmostEqual(report['RMSE_s'],np.sqrt(5.))
        self.assertAlmostEqual(report['MAE_s'],2.)
        self.assertAlmostEqual(report['pair_unweighted']['MSE_s2'],11/3)
        self.assertAlmostEqual(report['pair_percent_above']['1.0'],100/3)
        pairs=residual_statistics([np.array([1.,-1.]),np.array([3.])],'pairs')
        self.assertAlmostEqual(pairs['MSE_s2'],11/3)

    def test_active_run_refuses_full_diagnostics(self):
        with tempfile.TemporaryDirectory() as tmp:
            pre=Path(tmp);run=pre/'output/EIKONAL_INVERSION_run';run.mkdir(parents=True)
            lock=run/'.lock';lock.write_text('')
            with lock.open('rb') as stream:
                fcntl.flock(stream,fcntl.LOCK_EX|fcntl.LOCK_NB)
                with self.assertRaisesRegex(RuntimeError,'No Eikonal solve was started'):
                    with idle_guard(run,pre):self.fail('Active run was not blocked')
            with idle_guard(run,pre):pass

    def test_continuous_feasibility_bound_and_validation_weights(self):
        rows=[dict(event_id='A',excess_over_physical_bound_s=3.),
              dict(event_id='B',excess_over_physical_bound_s=1.),
              dict(event_id='B',excess_over_physical_bound_s=0.)]
        report=feasibility_report(rows,10)
        self.assertAlmostEqual(report['partial_whole_validation_continuous_MSE_lower_bound_s2'],.95)
        self.assertEqual(report['violating_pairs'],2)

    def test_spatial_selection_is_deterministic_and_has_unique_events(self):
        rows=[dict(event_id=str(i),cart=[i,0,0]) for i in range(10)]
        first=spatial_sample(rows,4,np.ones(3)*10)
        second=spatial_sample(list(reversed(rows)),4,np.ones(3)*10)
        self.assertEqual(first,second)
        self.assertEqual(len({r['event_id'] for r in first}),4)

    def test_utc_differences_never_use_origin_or_window_time(self):
        delta=utc('2025-03-03T17:14:42.780000Z')-utc('2025-03-03T17:14:31.651000Z')
        self.assertAlmostEqual(delta.total_seconds(),11.129)
        with self.assertRaises(ValueError):utc('2025-03-03T17:14:31.651000')


if __name__=='__main__':unittest.main()
