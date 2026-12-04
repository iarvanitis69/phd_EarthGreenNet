"""End-to-end FNN/CUDA adjoint verification on a small synthetic grid."""
from copy import deepcopy
import unittest
import torch

from eikonal_inversion.config import DEFAULTS
from eikonal_inversion.objective import Objective
from eikonal_inversion.verification import synthetic_grid, synthetic_events
from eikonal_fnn.model import CoordinateFNN, verify_network_gradients
from eikonal_fnn.verification import cpu_gpu_check


@unittest.skipUnless(torch.cuda.is_available(), 'CUDA device unavailable')
class CudaTests(unittest.TestCase):
    def test_complete_parameter_gradient_chain(self):
        torch.set_num_threads(1)
        config = deepcopy(DEFAULTS); config['device'] = 'gpu'
        self.assertTrue(cpu_gpu_check(config)['passed'])
        grid = synthetic_grid((3, 4, 3))
        objective = Objective(grid, synthetic_events(grid, count=2), config)
        model = CoordinateFNN(grid, [5, 5], 'tanh', 42).cuda()
        try: self.assertTrue(verify_network_gradients(model, objective)['passed'])
        finally: objective.close()


if __name__ == '__main__': unittest.main()
