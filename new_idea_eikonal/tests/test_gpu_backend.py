"""Forward/derivative/operator checks only: no optimizer, Optuna or inversion.

Tensor-CPU emulation verifies algebra without CUDA; separate CUDA-only tests
check the actual device when accessible, and are explicitly skipped otherwise.
"""
from copy import deepcopy
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np
from eikonal_inversion.solver import Solver,interpolation

try:
    import torch
except ImportError:
    torch=None


@unittest.skipUnless(torch is not None,'PyTorch required for tensor-operator tests')
class DeviceOperatorTests(unittest.TestCase):
    device='cpu'

    def setUp(self):
        from new_idea_eikonal.forward.gpu_backend import Backend
        self.rng=np.random.default_rng(42)
        self.solver=Solver((3,4,3),np.array([.1,.2,.3]),np.array([.4,.6,.7]))
        self.backend=Backend(self.solver,2,128,device=self.device)
        self.source=np.array([.23,.49,.71])
        self.receivers=np.array([self.source,self.solver.origin,
                                 self.solver.origin+np.array(self.solver.cell_shape)*self.solver.spacing,
                                 [.72,1.14,1.42]])
        self.s=.2+self.rng.uniform(-.02,.02,size=self.solver.cell_shape)

    def test_cell_map_and_transpose_match_existing_separable_operators(self):
        t=self.backend.tensor(self.s)
        mapped=self.backend.cell_map.nodes(t)
        np.testing.assert_allclose(mapped.cpu().numpy(),self.solver.nodes(self.s),rtol=1e-14,atol=1e-15)
        values=self.rng.normal(size=self.solver.shape)
        transposed=self.backend.cell_map.transpose(self.backend.tensor(values)).cpu().numpy()
        np.testing.assert_allclose(transposed,self.solver.cells_adjoint(values),rtol=1e-13,atol=1e-14)
        self.assertAlmostEqual(float(np.sum(mapped.cpu().numpy()*values)),float(np.sum(self.s*transposed)),places=12)

    def test_refined_map_with_singleton_axis_matches_existing_operators(self):
        from new_idea_eikonal.forward.gpu_backend import Backend
        solver=Solver((1,3,2),np.zeros(3),np.array([.4,.6,.7]),refinement=2)
        backend=Backend(solver,2,128,device=self.device)
        cells=self.rng.normal(size=solver.cell_shape)
        nodes=self.rng.normal(size=solver.shape)
        np.testing.assert_allclose(backend.cell_map.nodes(backend.tensor(cells)).cpu().numpy(),
                                   solver.nodes(cells),rtol=1e-13,atol=1e-14)
        np.testing.assert_allclose(backend.cell_map.transpose(backend.tensor(nodes)).cpu().numpy(),
                                   solver.cells_adjoint(nodes),rtol=1e-13,atol=1e-14)

    def test_vector_receiver_map_and_transpose_include_virtual_zero_source(self):
        geometry=self.backend.receiver_geometry(self.source,self.receivers)
        values=self.rng.normal(size=self.solver.shape);reference=[]
        forcing=np.zeros(self.solver.shape);coefficients=np.array([2.,-3.,.5,1.7])
        for receiver,c in zip(self.receivers,coefficients):
            if np.array_equal(receiver,self.source):reference.append(0.);continue
            ids,weights=interpolation((receiver-self.solver.origin)/self.solver.spacing,self.solver.shape)
            reference.append(values.ravel()[ids]@weights)
            np.add.at(forcing.ravel(),ids,c*weights)
        sampled=geometry.sample(self.backend.tensor(values)).cpu().numpy()
        np.testing.assert_allclose(sampled,reference,rtol=1e-14,atol=1e-14)
        np.testing.assert_allclose(geometry.forcing(self.backend.tensor(coefficients)).cpu().numpy(),forcing,rtol=1e-14,atol=1e-14)

    def test_geometry_is_reused_and_caches_are_bounded(self):
        with patch('new_idea_eikonal.forward.gpu_backend.interpolation',wraps=interpolation) as calls:
            first=self.backend.receiver_geometry(self.source,self.receivers)
            count=calls.call_count
            self.assertIs(first,self.backend.receiver_geometry(self.source,self.receivers.copy()))
            self.assertEqual(count,calls.call_count)
        for i in range(4):
            source=self.source+np.array([.01*i,0,0])
            self.backend.source_geometry(source);self.backend.receiver_geometry(source,self.receivers)
        self.assertLessEqual(len(self.backend.sources),2);self.assertLessEqual(len(self.backend.receivers),2)

    def test_forward_and_adjoint_match_cpu_fmm(self):
        tape=self.backend.solve(self.s,self.source);reference=self.solver.solve(self.s,self.source)
        actual=self.backend.sample(tape,self.source,self.receivers)
        expected=self.solver.sample(reference,self.receivers,self.source)
        np.testing.assert_allclose(actual,expected,rtol=1e-10,atol=1e-11)
        np.testing.assert_allclose(tape.sample(self.receivers,self.source,self.solver.origin,self.solver.spacing),actual,rtol=1e-14,atol=1e-14)
        coefficients=np.array([3.,-.3,.5,-1.7])
        actual_gradient=self.backend.backward(tape,self.source,self.receivers,coefficients)
        reference_gradient=self.solver.backward(reference,self.receivers,self.source,coefficients)
        np.testing.assert_allclose(actual_gradient,reference_gradient,rtol=1e-9,atol=1e-10)
        forcing=self.backend.receiver_geometry(self.source,self.receivers).forcing(self.backend.tensor(coefficients)).cpu().numpy()
        np.testing.assert_allclose(tape.adjoint(forcing),reference.adjoint(forcing),rtol=1e-9,atol=1e-10)

    def test_tangent_transpose_identity_and_directional_finite_difference(self):
        from new_idea_eikonal.gradients.discrete_adjoint import tangent
        tape=self.backend.solve(self.s,self.source)
        direction=self.rng.normal(size=self.s.shape)*.01
        jv=self.backend.tangent(tape,self.source,self.receivers,direction)
        reference=self.solver.solve(self.s,self.source)
        np.testing.assert_allclose(jv,tangent(SimpleNamespace(solver=self.solver),reference,
                                             self.source,self.receivers,direction),rtol=1e-9,atol=1e-10)
        weights=np.array([1.,-.7,.2,1.3])
        gradient=self.backend.backward(tape,self.source,self.receivers,weights)
        self.assertAlmostEqual(float(jv@weights),float(np.sum(direction*gradient)),places=10)
        for epsilon in (1e-3,1e-4):
            plus=self.backend.sample(self.backend.solve(self.s+epsilon*direction,self.source),self.source,self.receivers)
            minus=self.backend.sample(self.backend.solve(self.s-epsilon*direction,self.source),self.source,self.receivers)
            np.testing.assert_allclose(jv,(plus-minus)/(2*epsilon),rtol=1e-5,atol=1e-8)

    def test_transfer_boundaries_only_return_receiver_or_cell_vectors(self):
        tape=self.backend.solve(self.s,self.source);transfers=[]
        original=torch.Tensor.cpu
        def capture(tensor,*args,**kwargs):
            transfers.append(tensor.numel());return original(tensor,*args,**kwargs)
        with patch.object(torch.Tensor,'cpu',capture):
            self.backend.sample(tape,self.source,self.receivers)
            self.backend.tangent(tape,self.source,self.receivers,np.ones_like(self.s))
            self.backend.backward(tape,self.source,self.receivers,np.ones(len(self.receivers)))
        self.assertEqual(transfers,[len(self.receivers),len(self.receivers),self.s.size])


@unittest.skipUnless(torch is not None and torch.cuda.is_available(),'CUDA driver/device not accessible')
class CUDAOperatorTests(DeviceOperatorTests):
    device='cuda'

    def test_forward_and_adjoint_match_original_cuda_backend(self):
        legacy=Solver(self.solver.cell_shape,self.solver.origin,self.solver.spacing,device='gpu')
        reference=legacy.solve(self.s,self.source);tape=self.backend.solve(self.s,self.source)
        np.testing.assert_allclose(self.backend.sample(tape,self.source,self.receivers),
                                   legacy.sample(reference,self.receivers,self.source),rtol=1e-10,atol=1e-11)
        coefficients=np.array([3.,-.3,.5,-1.7])
        np.testing.assert_allclose(self.backend.backward(tape,self.source,self.receivers,coefficients),
                                   legacy.backward(reference,self.receivers,self.source,coefficients),rtol=1e-9,atol=1e-10)


@unittest.skipUnless(torch is not None,'PyTorch required for tensor-operator tests')
class ForwardIntegrationTests(unittest.TestCase):
    def test_cpu_and_tensor_backend_have_the_same_loss_gradient_and_jvp(self):
        from new_idea_eikonal.settings import load_config
        from new_idea_eikonal.verification import small_problem
        from new_idea_eikonal.forward.eikonal import Forward
        from new_idea_eikonal.forward.gpu_backend import Backend
        from new_idea_eikonal.loss.total_loss import Objective
        c=load_config();c['device']='cpu';grid,events,_,_=small_problem(c)
        reference=Forward(grid,c);device=Forward(grid,c)
        device.gpu=Backend(device.solver,2,128,device='cpu')
        # Test-only CPU tensor execution of precisely the production GPU branch.
        device.solver.device='gpu'
        contexts=[(e,e.reference,1/len(events)) for e in events[:2]]
        cpu=Objective(reference,contexts,c);native=Objective(device,contexts,c)
        a=np.full(grid.shape,.13)
        f,g,_=cpu.evaluate(a);native_f,native_g,_=native.evaluate(a)
        np.testing.assert_allclose(native_f,f,rtol=1e-10,atol=1e-11)
        np.testing.assert_allclose(native_g,g,rtol=1e-9,atol=1e-10)
        r,J,_=cpu.linearize(a);rr,JJ,_=native.linearize(a)
        rng=np.random.default_rng(12);v=rng.normal(size=a.size)
        np.testing.assert_allclose(JJ.matvec(v),J.matvec(v),rtol=1e-9,atol=1e-10)
        before=device.solves
        shifted=deepcopy(contexts)
        from new_idea_eikonal.spacetime.hypoinverse import Hypothesis
        shifted=[(e,Hypothesis(h.xyz.copy(),h.t0+.1),weight) for e,h,weight in shifted]
        Objective(device,shifted,c).evaluate(a,False)
        self.assertEqual(device.solves,before)

if __name__=='__main__':unittest.main()
