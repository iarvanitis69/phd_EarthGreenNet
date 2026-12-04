import tempfile
from pathlib import Path
import unittest

import h5py
import numpy as np
import torch

from earthgreen.architecture import make_model,load_problem
from earthgreen.workflow import prepare_observations
from earthgreen.tune import event_cross,train_epoch
from test_dispersion import ray_fixture,options
from test_eikonal import preprocessing


@unittest.skipUnless(torch.cuda.is_available(),'CUDA unavailable')
class DispersionCudaTests(unittest.TestCase):
    def test_beta_forward_backward_and_joint_step_on_cuda(self):
        with tempfile.TemporaryDirectory() as directory:
            pre=preprocessing(Path(directory))
            with h5py.File(pre/'tensor_data.hd5','r+') as archive:
                group=archive['events/a/station_pairs/A__B']
                for key in ('common_accepted_freqs_of_pair','D_phase1','D_phase2'):del group[key]
                group['common_accepted_freqs_of_pair']=[1.,8.]
                group['D_phase1']=np.exp(1j*np.array([.2,.7]));group['D_phase2']=np.exp(1j*np.array([-.1,-.3]))
            for method in ('standard','frequency_continuation','eikonal'):
                with self.subTest(method=method):
                    value=options();value['architecture']='eikonal' if method=='eikonal' else 'fnn'
                    value['frequency_dependent_slowness']['enabled']=True
                    if method=='eikonal':
                        obs,ids,xyz,edges,geometry=load_problem(pre/'tensor_data.hd5',['a'],pre/'config.yaml',value)
                        cg,ct=prepare_observations(obs,['a'],'cpu');gg,gt=prepare_observations(obs,['a'],'cuda');group='a'
                        profiles=tuple(np.full(len(ids),v) for v in (.1,.3,.18))
                    else:
                        cg,ct,profiles,grid,value=ray_fixture();edges=grid[2];geometry=None;group='train'
                        if method=='frequency_continuation':value['training_strategy']['name']=method
                        gg=cg
                        gg={name:[(a,b,i.cuda(),j.cuda()) for a,b,i,j in pairs] for name,pairs in cg.items()}
                        gt={key:tuple(tensor.cuda() for tensor in tensors) for key,tensors in ct.items()}
                    cpu=make_model(profiles,edges,value,geometry,beta_initial=.03)
                    gpu=make_model(profiles,edges,value,geometry,beta_initial=.03).cuda()
                    cl=event_cross(cpu,cg[group],ct);gl=event_cross(gpu,gg[group],gt)
                    ca,cb=torch.autograd.grad(cl,(cpu.a,cpu.beta));ga,gb=torch.autograd.grad(gl,(gpu.a,gpu.beta))
                    self.assertTrue(ga.is_cuda and gb.is_cuda)
                    torch.testing.assert_close(cl,gl.cpu(),rtol=1e-8,atol=1e-9)
                    torch.testing.assert_close(ca,ga.cpu(),rtol=1e-7,atol=1e-8)
                    torch.testing.assert_close(cb,gb.cpu(),rtol=1e-7,atol=1e-8)
                    optimizer=torch.optim.Adam(gpu.parameters(),lr=.01)
                    record=train_epoch(gpu,optimizer,gg,gt,0.,0.)
                    self.assertIn('beta',record);self.assertGreaterEqual(record['beta'],0)


if __name__=='__main__':unittest.main()
