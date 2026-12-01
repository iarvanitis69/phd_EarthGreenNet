import unittest
from unittest.mock import patch

import numpy as np
import torch

from earthgreen.eikonal import _March,solve,sample,nodal_slowness
from earthgreen.eikonal_gpu import DeviceMarch


class DeviceEikonalTests(unittest.TestCase):
    def test_device_algorithm_matches_fmm_and_adjoint_on_cpu_reference(self):
        s=torch.tensor(np.random.default_rng(42).uniform(.15,.3,(4,4,3)),dtype=torch.float64,requires_grad=True)
        nodes=nodal_slowness(s);source=[.3,.5,.7];h=[.3,.4,.5]
        expected=_March.apply(nodes,source,h);actual=DeviceMarch.apply(nodes,source,h)
        torch.testing.assert_close(actual,expected,rtol=1e-10,atol=1e-11)
        weights=torch.arange(expected.numel(),dtype=torch.float64).reshape(expected.shape)/expected.numel()
        first=torch.autograd.grad((expected*weights).sum(),s,retain_graph=True)[0]
        second=torch.autograd.grad((actual*weights).sum(),s)[0]
        torch.testing.assert_close(first,second,rtol=1e-9,atol=1e-10)

    def test_device_algorithm_gradcheck(self):
        s=torch.tensor(np.random.default_rng(22).uniform(.15,.3,(3,3,2)),dtype=torch.float64,requires_grad=True)
        def output(x):
            field=DeviceMarch.apply(nodal_slowness(x),[.21,.32,.43],[1.,1.,1.])
            return sample(field,[2.1,2.25,1.22],[0,0,0],[1,1,1])
        self.assertTrue(torch.autograd.gradcheck(output,(s,),eps=1e-6,atol=2e-6,rtol=2e-4))

    @unittest.skipUnless(torch.cuda.is_available(),'CUDA unavailable')
    def test_cuda_stays_on_device_and_matches_cpu_values_and_gradients(self):
        s=torch.tensor(np.random.default_rng(12).uniform(.15,.3,(4,4,3)),dtype=torch.float64,requires_grad=True)
        gpu=s.detach().cuda().requires_grad_()
        origin=[0,0,0];spacing=[.3,.4,.5];source=[.1,.2,.3];receiver=[1.,1.2,1.3]
        cpu_time=sample(solve(s,source,origin,spacing),receiver,origin,spacing)
        cpu_gradient=torch.autograd.grad(cpu_time,s)[0]
        with patch('torch.Tensor.cpu',side_effect=AssertionError('Unexpected CPU field transfer')), \
             patch('earthgreen.eikonal._March.apply',side_effect=AssertionError('CPU FMM called from CUDA')):
            time=sample(solve(gpu,source,origin,spacing),receiver,origin,spacing)
            gradient=torch.autograd.grad(time,gpu)[0]
            self.assertTrue(time.is_cuda);self.assertTrue(gradient.is_cuda)
            self.assertTrue(torch.isfinite(gradient).all());self.assertGreater(float(gradient.norm()),0)
        torch.testing.assert_close(time.cpu(),cpu_time,rtol=1e-10,atol=1e-10)
        torch.testing.assert_close(gradient.cpu(),cpu_gradient,rtol=1e-8,atol=1e-9)
        direction=torch.randn_like(gpu);direction/=direction.norm();epsilon=1e-5
        with torch.no_grad():
            high=sample(solve(gpu+epsilon*direction,source,origin,spacing),receiver,origin,spacing)
            low=sample(solve(gpu-epsilon*direction,source,origin,spacing),receiver,origin,spacing)
        torch.testing.assert_close((gradient*direction).sum(),(high-low)/(2*epsilon),rtol=2e-5,atol=1e-7)


if __name__=='__main__':unittest.main()
