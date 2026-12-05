"""Stopping-policy simulation only; no Optuna, solver or inversion execution."""
from pathlib import Path
import tempfile
import unittest
import yaml
from new_idea_eikonal.spacetime.stopping import TrialStopping
from new_idea_eikonal.settings import load_config,DEFAULT_PATH


class TrialStoppingTests(unittest.TestCase):
    def state(self,**changes):
        settings=dict(max_trials=500,minimum_trials=100,patience=50,relative_improvement=.001)
        settings.update(changes)
        return TrialStopping(**settings)

    def test_constant_loss_cannot_stop_before_100(self):
        state=self.state()
        for n in range(1,100):
            state.observe(1.)
            self.assertIsNone(state.reason,n)
        state.observe(1.)
        self.assertEqual(state.completed,100);self.assertEqual(state.stagnant,99)
        self.assertEqual(state.reason,'loss_plateau')

    def test_continuing_meaningful_improvement_reaches_500(self):
        state=self.state()
        for n in range(1,500):
            state.observe(100*.99**n)
            self.assertIsNone(state.reason,n)
        state.observe(100*.99**500)
        self.assertEqual(state.completed,500);self.assertEqual(state.reason,'trial_limit')

    def test_significant_improvement_resets_full_patience(self):
        state=self.state()
        for _ in range(79):state.observe(100.)
        state.observe(99.)  # trial 80, improvement > 0.1%
        self.assertEqual(state.stagnant,0)
        for _ in range(49):
            state.observe(99.)
            self.assertIsNone(state.reason)
        state.observe(99.)
        self.assertEqual(state.completed,130);self.assertEqual(state.reason,'loss_plateau')

    def test_small_gains_accumulate_against_last_significant_best(self):
        state=self.state();state.observe(100.);state.observe(99.95)
        self.assertEqual(state.stagnant,1);self.assertEqual(state.reference_loss,100.)
        state.observe(99.9)  # exactly 0.1% from the last significant reference
        self.assertEqual(state.stagnant,0);self.assertEqual(state.reference_loss,99.9)
        self.assertEqual(state.best_loss,99.9)

    def test_threshold_is_relative_even_for_tiny_losses(self):
        state=self.state();state.observe(1e-10);state.observe(1e-10*.9995)
        self.assertEqual(state.stagnant,1)
        state.observe(1e-10*.998)
        self.assertEqual(state.stagnant,0)

    def test_zero_loss_is_finite_and_equal_scores_do_not_reset(self):
        state=self.state()
        for _ in range(100):state.observe(0.)
        self.assertEqual(state.stagnant,99);self.assertEqual(state.reason,'loss_plateau')

    def test_optional_target_cannot_bypass_minimum(self):
        state=self.state(target_loss=1e-6)
        for n in range(99):
            state.observe(1e-10)
            self.assertIsNone(state.reason)
        state.observe(1e-10)
        self.assertEqual(state.reason,'target_loss_reached')

    def test_replay_preserves_patience_after_resume(self):
        values=[100.]*79+[99.]+[99.]*20
        continuous=self.state()
        for value in values:continuous.observe(value)
        resumed=self.state()
        for value in values:resumed.observe(value)
        self.assertEqual(vars(continuous),vars(resumed))
        for _ in range(30):
            continuous.observe(99.);resumed.observe(99.)
        self.assertEqual(vars(continuous),vars(resumed))
        self.assertEqual(resumed.completed,130);self.assertEqual(resumed.reason,'loss_plateau')

    def test_invalid_budget_threshold_and_nonfinite_loss_are_rejected(self):
        for changes in (dict(max_trials=99),dict(minimum_trials=0),dict(patience=0),
                        dict(relative_improvement=-.001),dict(relative_improvement=float('nan'))):
            with self.subTest(changes=changes),self.assertRaises(ValueError):self.state(**changes)
        state=self.state()
        with self.assertRaises(ValueError):state.observe(float('nan'))
        self.assertEqual(state.completed,0)

    def test_both_yaml_profiles_have_requested_policy_without_absolute_target(self):
        for path in (DEFAULT_PATH,DEFAULT_PATH.with_name('single_event_mid_depth.yaml')):
            with self.subTest(path=path):
                c=load_config(path);s=c['search']
                self.assertEqual((s['trials'],s['minimum_trials'],s['no_improvement_patience']),(500,100,50))
                self.assertEqual(s['minimum_relative_loss_improvement'],.001)
                self.assertIsNone(s['target_loss']);self.assertIsNone(c['verification']['synthetic_target_loss'])

    def test_configuration_rejects_minimum_above_synthetic_budget(self):
        c=yaml.safe_load(DEFAULT_PATH.read_text());c['verification']['synthetic_trials']=99
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'invalid.yaml';p.write_text(yaml.safe_dump(c))
            with self.assertRaisesRegex(ValueError,'synthetic_trials'):load_config(p)

if __name__=='__main__':unittest.main()
