"""Validate diagnostic derivatives against independent finite differences."""
import unittest

import numpy as np
import torch

from earthgreen.data import Ray
from earthgreen.diagnose_gradients import analyze
from earthgreen.model import EarthGreenNet


class DiagnosticTests(unittest.TestCase):
    def test_gradients_normalization_and_state_preservation(self):
        model = EarthGreenNet([.1, .1], [.4, .4], [.2, .25], [[0, 1], [1, 0]])
        first = Ray('e', 'A', np.array([0, 1]), np.array([2., 3.]), np.array([1., 2.]),
                    np.exp(1j * np.array([.2, .4])), np.ones(2, bool), 1, 'L')
        second = Ray('e', 'B', np.array([0, 1]), np.array([1., 1.]), np.array([1., 2.]),
                     np.exp(1j * np.array([.6, .8])), np.ones(2, bool), 1, 'L')
        tensors = {id(r): tuple(torch.from_numpy(a) for a in (r.indices, r.lengths, r.frequencies, r.phase))
                   for r in (first, second)}
        groups = {'e': [(first, second, np.array([0, 1]), np.array([0, 1]))]}
        counts = dict(paired_frequency_samples=2, directed_neighbor_edges=2, prior_voxels=2)
        original = model.a.detach().numpy().copy()
        results, grads = analyze(model, groups, tensors, counts, (.01, .001))
        self.assertEqual(results['sum']['loss']['prior'], 0.)
        np.testing.assert_array_equal(grads['sum']['prior'], 0.)
        self.assertIsNone(model.a.grad)
        np.testing.assert_array_equal(model.a.detach().numpy(), original)
        # Also evaluate away from the reference so the prior derivative is nonzero.
        with torch.no_grad():
            model.a.add_(torch.tensor([.2, -.1], dtype=torch.float64))
        original = model.a.detach().numpy().copy()
        results, grads = analyze(model, groups, tensors, counts, (.01, .001))
        self.assertGreater(results['sum']['gradient_l2']['prior'], 0.)
        np.testing.assert_array_equal(model.a.detach().numpy(), original)

        def numpy_losses(logits):
            s = .1 + .3 / (1 + np.exp(-logits))
            g1 = np.exp(-2j * np.pi * first.frequencies * (first.lengths @ s))
            g2 = np.exp(-2j * np.pi * second.frequencies * (second.lengths @ s))
            c = np.sum(abs(first.phase * g2 - second.phase * g1) ** 2)
            spatial = 2 * (s[0] - s[1]) ** 2
            prior = np.sum((s - np.array([.2, .25])) ** 2)
            return dict(cross=c, spatial=spatial, prior=prior, weighted_spatial=.01 * spatial,
                        weighted_prior=.001 * prior, total=c + .01 * spatial + .001 * prior)

        # Independent NumPy physics plus central differences validate every derivative.
        epsilon = 1e-5
        for term in grads['sum']:
            numerical = []
            for index in range(2):
                shift = np.zeros(2)
                shift[index] = epsilon
                numerical.append((numpy_losses(original + shift)[term] - numpy_losses(original - shift)[term]) / (2 * epsilon))
            np.testing.assert_allclose(grads['sum'][term], numerical, rtol=1e-6, atol=1e-9)
            np.testing.assert_allclose(grads['mean'][term], grads['sum'][term] / 2, atol=1e-12)
            self.assertAlmostEqual(results['sum']['loss'][term], numpy_losses(original)[term], places=12)


if __name__ == '__main__':
    unittest.main()
