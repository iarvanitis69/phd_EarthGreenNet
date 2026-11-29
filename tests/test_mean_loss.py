import unittest
import torch
from earthgreen.model import EarthGreenNet,cross_loss

class MeanLossTests(unittest.TestCase):
    def test_cross_mean_and_gradient_do_not_scale_with_duplicate_samples(self):
        g=torch.tensor([2.,4.],dtype=torch.float64,requires_grad=True)
        loss=cross_loss(torch.ones(2),torch.zeros(2),torch.ones(2),g)
        self.assertEqual(loss.item(),10.)
        grad=torch.autograd.grad(loss,g)[0]
        doubled=torch.cat([g,g])
        repeated=cross_loss(torch.ones(4),torch.zeros(4),torch.ones(4),doubled)
        torch.testing.assert_close(torch.autograd.grad(repeated,g)[0],grad)
        self.assertEqual(cross_loss(torch.ones(2),torch.zeros(2),torch.ones(2),g,reduction='sum').item(),20.)
        self.assertEqual(cross_loss(torch.ones(2),torch.zeros(2),torch.ones(2),g,weights=[2,1]).item(),12.)

    def test_regularization_means_and_empty_spatial_graph(self):
        model=EarthGreenNet([.1,.1],[.4,.4],[.2,.25],[[0,1],[1,0]])
        raw=model.regularization(reduction='sum')
        means=model.regularization()
        for a,b in zip(raw,means):
            torch.testing.assert_close(a/2,b)
        empty=EarthGreenNet([.1],[.4],[.2],[])
        spatial,_=empty.regularization()
        self.assertEqual(spatial.item(),0.)
        self.assertTrue(torch.isfinite(torch.autograd.grad(spatial,empty.a)[0]).all())
