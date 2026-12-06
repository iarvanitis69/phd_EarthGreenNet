"""Preserve terminal outcomes and physical parameters during cap-only diagnostics."""
import unittest
from incremental_eikonal_inversion.diagnose_convergence import pending_cases,combined_summary,budget_config,trend
from incremental_eikonal_inversion.settings import load_config


class DiagnosisTests(unittest.TestCase):
    def test_only_iteration_exhaustion_is_selected_for_extension(self):
        rows=[dict(control='same_active_rays',context='case',trial=i,mode='arithmetic',convergence_state=state)
              for i,state in enumerate(('converged','cycle','iteration_budget_exhausted'))]
        self.assertEqual(pending_cases(rows),{('same_active_rays','case',2)})

    def test_larger_cap_does_not_change_physics_bounds_or_tolerances(self):
        c=load_config();initial=c['processing']['max_geometry_passes'];small=budget_config(c,'path_length_weighted',12);large=budget_config(c,'path_length_weighted',100)
        self.assertNotEqual(small['config_id'],large['config_id'])
        for value in (small,large):value.pop('config_id');value['processing'].pop('max_geometry_passes')
        self.assertEqual(small,large)
        self.assertEqual(c['processing']['max_geometry_passes'],initial)

    def test_confirmed_cycle_is_retained_and_unresolved_outcome_is_replaced(self):
        original=[];extensions=[]
        for control in ('same_active_rays','same_zero_model'):
            for mode in ('arithmetic','path_length_weighted'):
                for i,state in enumerate(('cycle','iteration_budget_exhausted')):
                    original.append(dict(control=control,context='case',trial=i,mode=mode,
                        convergence_state=state,accepted=False,wall_s=.1))
                extensions.append(dict(control=control,context='case',trial=1,mode=mode,limit=24,
                    convergence_state='converged',accepted=True,wall_s=.2))
        for row in combined_summary(original,extensions,[24]):
            self.assertEqual(row['cycles'],1);self.assertEqual(row['problematic_trials'],1)
            self.assertEqual(row['iteration_budget_exhausted'],0);self.assertEqual(row['reused_already_terminal_trials'],1)
        with self.assertRaisesRegex(ValueError,'Missing extension'):
            combined_summary(original,[],[24])

    def test_trend_reports_decay_and_constant_amplitude_without_changing_acceptance(self):
        shrinking=[dict(max_abs_delta_a=v,l2_delta_a=2*v) for v in (1.,.5,.25,.125)]
        plateau=[dict(max_abs_delta_a=1.,l2_delta_a=2.) for _ in range(4)]
        self.assertEqual(trend(shrinking)['tail_median_step_ratio'],.5)
        self.assertEqual(trend(plateau)['tail_median_step_ratio'],1.)

if __name__=='__main__':unittest.main()
