import unittest

import numpy as np
import torch

from earthgreen.data import Ray
from earthgreen.diagnose_signal import aggregate, bootstrap_diagnostics, cosine, event_gradients, finite_difference, sigmoid_diagnostics
from earthgreen.model import EarthGreenNet
from earthgreen.workflow import prepare_observations


class SignalDiagnosticsTests(unittest.TestCase):
    def test_gradients_depend_on_phase_and_match_finite_difference(self):
        model = EarthGreenNet([.1]*3,[.4]*3,[.2]*3,[[0,1],[1,0]],reference_centered=True)
        rays = []
        for event,phase in (('a',.6),('b',-.6)):
            for station,index,length,angle in (('A',0,1.,phase),('B',1,1.3,0.)):
                rays.append(Ray(event,station,np.array([index]),np.array([length]),np.array([1.,2.]),
                    np.full(2,np.exp(1j*angle)),np.ones(2,dtype=bool),None,'L'))
        groups,tensors = prepare_observations(rays,['a','b'],'cpu')
        before = model.a.detach().clone()
        losses,counts,gradients = event_gradients(model,groups,tensors)
        self.assertTrue(np.isfinite(gradients).all())
        self.assertGreater(np.linalg.norm(gradients[0]-gradients[1]),.01)
        self.assertTrue((gradients[:,2] == 0).all())
        _,gradient = aggregate(losses,counts,gradients,[0,1])
        for check in finite_difference(model,groups,tensors,gradient):
            self.assertLess(check['relative_error'],1e-6)
        torch.testing.assert_close(before,model.a,rtol=0,atol=0)
        self.assertIsNone(model.a.grad)

    def test_saturation_checks_effective_logit_and_zero_gradients_are_supported(self):
        model = EarthGreenNet([.1]*3,[.4]*3,[.2]*3,[],reference_centered=True)
        initial = np.zeros(3)
        self.assertEqual(sigmoid_diagnostics(model,initial)['voxels_near_bounds']['0.001'],0)
        with torch.no_grad():
            model.a.copy_(torch.tensor([40.,-40.,0.]))
        result = sigmoid_diagnostics(model,initial)
        self.assertEqual(result['voxels_near_bounds']['0.001'],2)
        self.assertEqual(result['sigmoid_derivative_below_1e_3'],2)
        self.assertEqual(result['a_changed_from_initial'],2)
        self.assertIsNone(cosine(np.zeros(3),np.ones(3)))
        bootstrap = bootstrap_diagnostics(np.zeros((2,3)),np.ones(2),np.zeros(3),draws=5)
        self.assertIsNone(bootstrap['cosine_with_full_gradient'])


if __name__ == '__main__':
    unittest.main()
