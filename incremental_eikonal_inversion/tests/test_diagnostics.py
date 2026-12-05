"""Failure percentages must have inspectable, non-diluted denominators."""
import json
from pathlib import Path
import tempfile
import unittest
import optuna
from incremental_eikonal_inversion.diagnostics import save_search,aggregate


class DiagnosticTests(unittest.TestCase):
    def test_trial_and_event_rates_and_rejected_voxel_union(self):
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            for eid in ('accepted','failed'):
                folder=root/eid;folder.mkdir()
                study=optuna.create_study()
                rejected=study.ask();rejected.set_user_attr('rejection_reason','geometry cycle')
                rejected.set_user_attr('rejection_diagnostics',dict(changed_slowness_voxels=[2,3],geometry_changed_voxels=[3,4]))
                study.tell(rejected,state=optuna.trial.TrialState.PRUNED)
                if eid=='accepted':
                    completed=study.ask();completed.set_user_attr('losses',{eid:.2});study.tell(completed,.3)
                save_search(folder,eid,[study],adjust_rays=True)
            summary=aggregate(root)
            self.assertEqual(summary['attempted_trials'],3)
            self.assertAlmostEqual(summary['geometry_rejected_percent'],200/3)
            self.assertEqual(summary['events_without_any_acceptable_solution_percent'],50.)
            self.assertEqual(summary['affected_voxels'],2)
            self.assertEqual(summary['accepted_event_mse_s2']['min'],.2)

    def test_location_only_trials_do_not_dilute_geometry_rate(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);study=optuna.create_study();t=study.ask();study.tell(t,0.)
            save_search(root,'one',[study],adjust_rays=False)
            output=aggregate(root)
            self.assertEqual(output['attempted_trials'],0)
            self.assertIsNone(output['geometry_rejected_percent'])

    def test_equal_voxel_indices_in_different_grids_are_not_merged(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            for grid in ('grid_one','grid_two'):
                folder=root/grid;folder.mkdir()
                study=optuna.create_study();trial=study.ask()
                trial.set_user_attr('rejection_reason','cycle')
                trial.set_user_attr('rejection_diagnostics',dict(changed_slowness_voxels=[0]))
                study.tell(trial,state=optuna.trial.TrialState.PRUNED)
                save_search(folder,grid,[study],adjust_rays=True,grid_id=grid)
            result=aggregate(root)
            self.assertEqual(result['affected_voxels'],2)
            self.assertEqual(len(result['affected_voxels_by_grid']),2)

if __name__=='__main__':
    unittest.main()
