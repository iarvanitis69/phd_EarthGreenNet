import yaml
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from earthgreen.data import Ray
from earthgreen.model import EarthGreenNet
from earthgreen.phase_experiments import PackedCross, check_equivalence, filter_band, run_experiment
from earthgreen.workflow import prepare_observations


class PhaseExperimentTests(unittest.TestCase):
    def data(self):
        rays=[]
        for event in ('one','two'):
            for name,indices,lengths,angle in (('A',[0,0,1],[.3,.7,.5],.6),('B',[1,2],[.4,1.],0.)):
                frequencies=np.array([.25,.5,1.,2.,3.,30.,31.])
                rays.append(Ray(event,name,np.array(indices),np.array(lengths),frequencies,
                    np.full(len(frequencies),np.exp(1j*angle)),np.ones(len(frequencies),dtype=bool),None,'L'))
        return prepare_observations(rays,['one','two'],'cpu')

    def test_bands_preserve_data_and_packed_loss_gradient_matches_production(self):
        groups,tensors=self.data()
        selected=filter_band(groups,high=2.)
        self.assertEqual(sum(len(pair[2]) for pairs in selected.values() for pair in pairs),6)
        self.assertEqual(sum(len(pair[2]) for pairs in groups.values() for pair in pairs),14)
        exact=filter_band(groups,single=.5)
        self.assertEqual(sum(len(pair[2]) for pairs in exact.values() for pair in pairs),2)
        self.assertFalse(filter_band(groups,single=.7))
        model=EarthGreenNet([.1]*3,[.4]*3,[.2]*3,[],reference_centered=True)
        packed=PackedCross(selected,tensors,3)
        reports=check_equivalence(model,packed,selected,tensors)
        self.assertLess(max(r['gradient_max_absolute_difference'] for r in reports),1e-10)
        torch.testing.assert_close(model.a,torch.zeros_like(model.a),rtol=0,atol=0)
        self.assertIsNone(model.a.grad)

    def test_fixed_epoch_budget_and_missing_exact_validation(self):
        groups,tensors=self.data()
        train=filter_band({'one':groups['one']},single=.5)
        common={'validation_low':PackedCross(filter_band(groups,high=2.),tensors,3),
                'validation_wide':PackedCross(filter_band(groups,high=30.),tensors,3)}
        settings=yaml.safe_load((Path(__file__).resolve().parents[1]/'configuration.yaml').read_text())
        settings['device']='cpu'
        grid=(np.array(['0,0,0','1,0,0','2,0,0']),np.zeros((3,3)),np.empty((0,2),dtype=np.int64))
        profiles=tuple(np.full(3,value) for value in (.1,.4,.2))
        with tempfile.TemporaryDirectory() as directory:
            folder=Path(directory)/'experiment'
            result,history=run_experiment(1,folder,train,tensors,grid,profiles,np.zeros(3),settings,3,
                {},common,'0.5',.5)
            self.assertEqual([row['epoch'] for row in history],[1,2,3])
            self.assertIsNone(result['final_validation_matching_band'])
            self.assertTrue(np.isfinite(result['final_validation_low']))
            self.assertLess(result['final_cross'],result['initial_cross'])
            checkpoint=torch.load(folder/'checkpoint.pt',weights_only=False)
            self.assertEqual(checkpoint['epoch'],3)
            self.assertEqual((checkpoint['lambda1'],checkpoint['lambda2']),(0.,0.))
            with np.load(folder/'initial_state.npz') as data:
                np.testing.assert_array_equal(data['a'],np.zeros(3))


if __name__=='__main__':unittest.main()
