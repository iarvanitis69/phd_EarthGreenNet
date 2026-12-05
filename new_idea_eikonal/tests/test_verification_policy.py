"""Pure acceptance-policy checks: no solver, Optuna or inversion is executed."""
from types import SimpleNamespace
import unittest
import numpy as np
from new_idea_eikonal.spacetime.hypoinverse import Hypothesis
from new_idea_eikonal.spacetime.search_bounds import SearchRegion
from new_idea_eikonal.verification import synthetic_acceptance


class VerificationPolicyTests(unittest.TestCase):
    def setUp(self):
        self.a=np.zeros((2,2,2));self.s=np.full((2,2,2),.2)
        self.grid=SimpleNamespace(minimum=np.full((2,2,2),.1),maximum=np.full((2,2,2),.3))
        self.region=SearchRegion(np.array([10.,10.,10.]),6.5,np.zeros(3),np.full(3,24.),-1.,1.)
        self.h=Hypothesis(np.array([13.,10.,10.]),-.7)
        self.metrics=dict(data=.01,spatial=.001,prior=.002,total=.02)

    def check(self):
        return synthetic_acceptance(self.a,self.s,self.grid,self.h,self.region,self.metrics,self.metrics)

    def test_in_bounds_source_has_no_unrequested_truth_error_threshold(self):
        # A 3 km shift and a 0.7 s shift are admitted by the configured region.
        result=self.check()
        self.assertTrue(result['passed']);self.assertTrue(result['recovery_is_diagnostic'])

    def test_outside_sphere_is_rejected(self):
        self.h=Hypothesis(np.array([17.,10.,10.]),0.)
        self.assertFalse(self.check()['passed'])

    def test_outside_time_window_is_rejected(self):
        self.h=Hypothesis(np.array([10.,10.,10.]),1.01)
        self.assertFalse(self.check()['passed'])

    def test_outside_physical_model_bounds_is_rejected(self):
        self.s[0,0,0]=.31
        self.assertFalse(self.check()['passed'])

    def test_nonfinite_model_or_metrics_is_rejected(self):
        self.a[0,0,0]=np.nan
        self.assertFalse(self.check()['passed'])
        self.a[:]=0;self.metrics['total']=float('nan')
        self.assertFalse(self.check()['passed'])

if __name__=='__main__':unittest.main()
