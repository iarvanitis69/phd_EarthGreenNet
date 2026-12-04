from copy import deepcopy
from pathlib import Path
from datetime import datetime
import json
import tempfile
import unittest
from unittest.mock import patch,MagicMock

import h5py
import numpy as np
import torch
import yaml

from earthgreen.architecture import make_model,load_problem
from earthgreen.dispersion import DEFAULTS,dispersion_settings,beta_grid
from earthgreen.strategy import select_band
from earthgreen.tune import event_cross,train_epoch,evaluate
from earthgreen.workflow import prepare_observations,fit,training_support
from earthgreen.beta_search import search_beta
from test_frequency_continuation import fixture
from test_eikonal import preprocessing as eikonal_preprocessing
from test_runs import preprocessing as ray_preprocessing


def options():
    value=yaml.safe_load((Path(__file__).resolve().parents[1]/'configuration.yaml').read_text())
    value['device']='cpu';value['frequency_dependent_slowness']=DEFAULTS.copy()
    return value


def ray_fixture():
    groups,tensors,profiles,grid,value=fixture()
    value['architecture']='fnn';value['training_strategy']['name']='standard'
    value['frequency_dependent_slowness']=dict(DEFAULTS,enabled=True)
    groups=select_band(groups,.5,30.)
    profiles=tuple(np.array([v]) for v in (.1,.3,.18))
    truth=make_model(profiles,grid[2],value,beta_initial=.05)
    with torch.no_grad():
        for pairs in groups.values():
            for first,second,_,_ in pairs:
                for ray in (first,second):
                    indices,lengths,frequencies,_=tensors[id(ray)]
                    tensors[id(ray)]=(indices,lengths,frequencies,truth(indices,lengths,frequencies))
    return groups,tensors,profiles,grid,value


class DispersionTests(unittest.TestCase):
    def test_default_grid_and_configuration_validation(self):
        values=beta_grid({})
        self.assertEqual(len(values),101);self.assertEqual((values[0],values[-1]),(0.,.1))
        self.assertEqual(values[37],.037)
        self.assertFalse(dispersion_settings({})['enabled'])
        for update in ({'enabled':'true'},{'reference_frequency_hz':0},{'beta_min':-.1},{'beta_step':.003},{'sampler':'tpe'}):
            with self.assertRaises(ValueError):dispersion_settings({'frequency_dependent_slowness':update})

    def test_disabled_is_identical_and_zero_beta_reproduces_all_methods(self):
        with tempfile.TemporaryDirectory() as directory:
            pre=eikonal_preprocessing(Path(directory))
            for method in ('standard','frequency_continuation','eikonal'):
                with self.subTest(method=method):
                    value=options();value['architecture']='eikonal' if method=='eikonal' else 'fnn'
                    if method=='frequency_continuation':value['training_strategy']['name']=method
                    if method=='eikonal':
                        obs,ids,xyz,edges,geometry=load_problem(pre/'tensor_data.hd5',['a'],pre/'config.yaml',value)
                        groups,tensors=prepare_observations(obs,['a'],'cpu');group=groups['a']
                        profiles=tuple(np.full(len(ids),v) for v in (.1,.3,.18))
                    else:
                        groups,tensors,profiles,grid,_=ray_fixture();group=groups['train'];edges=grid[2];geometry=None
                    absent=deepcopy(value);absent.pop('frequency_dependent_slowness')
                    original=make_model(profiles,edges,absent,geometry)
                    disabled=make_model(profiles,edges,value,geometry)
                    self.assertEqual(type(original),type(disabled));self.assertFalse(hasattr(disabled,'beta'))
                    for key in original.state_dict():torch.testing.assert_close(original.state_dict()[key],disabled.state_dict()[key],rtol=0,atol=0)
                    torch.testing.assert_close(event_cross(original,group,tensors),event_cross(disabled,group,tensors),rtol=0,atol=0)
                    enabled=deepcopy(value);enabled['frequency_dependent_slowness']['enabled']=True
                    model=make_model(profiles,edges,enabled,geometry,beta_initial=0.)
                    self.assertTrue(bool((model.reference_logits()!=0).any()))
                    torch.testing.assert_close(model.slowness(),original.slowness(),rtol=0,atol=0)
                    torch.testing.assert_close(event_cross(model,group,tensors),event_cross(original,group,tensors),rtol=1e-12,atol=1e-12)
                    before=model.regularization()
                    with torch.no_grad():model.beta.fill_(.08)
                    for a,b in zip(before,model.regularization()):torch.testing.assert_close(a,b,rtol=0,atol=0)
                    self.assertTrue((model.slowness(.5)>=model.slowness(30.)).all())

    def test_grid_sampler_runs_101_fixed_initialization_trials_without_optimizer(self):
        groups,tensors,profiles,grid,value=ray_fixture()
        model=make_model(profiles,grid[2],value)
        a0=model.reference_logits().detach().clone();initial_a=model.a.detach().clone()
        with tempfile.TemporaryDirectory() as directory,patch('torch.optim.Adam',side_effect=AssertionError('No optimizer in beta grid')), \
             patch('torch.Tensor.backward',side_effect=AssertionError('No backpropagation in beta grid')):
            folder=Path(directory)/'grid'
            beta=search_beta(folder,model,groups,tensors,value,torch.tensor([0]),lambda *a,**k:None)
            self.assertAlmostEqual(beta,.05)
            self.assertEqual(len((folder/'history.jsonl').read_text().splitlines()),101)
            report=json.loads((folder/'best.json').read_text())
            self.assertEqual(report['pilot_event_ids'],['train']);self.assertEqual(report['trials'],101)
            self.assertGreater(report['reduction_percent'],99.999)
            self.assertTrue((folder/'cross_vs_beta.png').is_file())
        torch.testing.assert_close(model.a,initial_a,rtol=0,atol=0)
        torch.testing.assert_close(model.reference_logits(),a0,rtol=0,atol=0)
        self.assertIsNone(model.a.grad);self.assertIsNone(model.beta.grad)

    def test_joint_optimizer_updates_logits_and_beta_with_nonnegative_projection(self):
        groups,tensors,profiles,grid,value=ray_fixture()
        model=make_model(profiles,grid[2],value,beta_initial=.01)
        initial=model.a.detach().clone();optimizer=torch.optim.Adam(model.parameters(),lr=.01)
        record=train_epoch(model,optimizer,groups,tensors,0.,0.,prior_indices=torch.tensor([0]))
        self.assertFalse(torch.equal(initial,model.a));self.assertNotEqual(float(model.beta.detach()),.01)
        self.assertGreaterEqual(record['beta'],0.);self.assertTrue(torch.isfinite(model.beta.grad))
        with torch.no_grad():model.beta.fill_(-.2)
        model.project_beta();self.assertEqual(float(model.beta.detach()),0.)

    def test_beta_and_logit_gradients_match_finite_difference_for_rays_and_eikonal(self):
        with tempfile.TemporaryDirectory() as directory:
            pre=eikonal_preprocessing(Path(directory))
            for architecture in ('fnn','eikonal'):
                value=options();value['architecture']=architecture;value['frequency_dependent_slowness']['enabled']=True
                if architecture=='fnn':
                    groups,tensors,profiles,grid,value=ray_fixture();edges=grid[2];geometry=None;group=groups['train']
                else:
                    obs,ids,xyz,edges,geometry=load_problem(pre/'tensor_data.hd5',['a'],pre/'config.yaml',value)
                    groups,tensors=prepare_observations(obs,['a'],'cpu');group=groups['a'];profiles=tuple(np.full(len(ids),v) for v in (.1,.3,.18))
                model=make_model(profiles,edges,value,geometry,beta_initial=.03)
                loss=event_cross(model,group,tensors);ga,gb=torch.autograd.grad(loss,(model.a,model.beta))
                self.assertGreater(float(ga.norm()),0);self.assertGreater(abs(float(gb)),0)
                original=float(model.beta.detach());epsilon=1e-5;values=[]
                with torch.no_grad():
                    for sign in (-1,1):
                        model.beta.fill_(original+sign*epsilon);values.append(float(event_cross(model,group,tensors)))
                    model.beta.fill_(original)
                self.assertAlmostEqual(float(gb),(values[1]-values[0])/(2*epsilon),places=6)

    def test_enabled_pilot_loads_only_published_pilot_and_all_stages_save_beta(self):
        from earthgreen.runs import TrainingRun,create_run,STEPS
        for method in ('standard','frequency_continuation','eikonal'):
            with self.subTest(method=method),tempfile.TemporaryDirectory() as directory,patch('earthgreen.workflow.save_curves'):
                root=Path(directory);pre=eikonal_preprocessing(root) if method=='eikonal' else ray_preprocessing(root)
                value=options();value['architecture']='eikonal' if method=='eikonal' else 'fnn'
                value['frequency_dependent_slowness'].update(enabled=True,beta_max=.002)
                value['exploration']['epochs']=2;value['optuna'].update(epochs=3,trials=1)
                if method=='frequency_continuation':
                    value['training_strategy']['name']=method
                    for row in value['training_strategy']['stages']:row.update(epochs=1,pilot_epochs=1)
                template=root/'template.yaml';template.write_text(yaml.safe_dump(value))
                path=create_run(pre,template,now=datetime(2026,12,2,12,0,0))
                original_load=load_problem;loaded=[]
                def pilot_only(source,event_ids,*args):
                    loaded.append(list(event_ids));self.assertEqual(event_ids,['a'])
                    return original_load(source,event_ids,*args)
                with patch('earthgreen.workflow.load_problem',side_effect=pilot_only):TrainingRun(path).execute('pilot')
                self.assertEqual(loaded,[['a']])
                report=json.loads((path/'pilot_training/beta_search/best.json').read_text())
                self.assertEqual(report['pilot_event_ids'],['a']);self.assertEqual(report['trials'],3)
                initial=np.load(path/'pilot_training/initial_state.npz')
                self.assertEqual(float(initial['beta']),report['beta_best'])
                for step in STEPS[1:]:TrainingRun(path).execute(step)
                self.assertTrue(all(v['valid'] for v in TrainingRun(path).statuses().values()))
                for folder in ('pilot_training','optuna/trial_000','optuna/trial_001','training'):
                    cp=torch.load(path/folder/'checkpoint.pt',weights_only=False)
                    self.assertIn('beta',cp['model']);self.assertGreaterEqual(float(cp['model']['beta']),0)
                    self.assertTrue(all('beta' in json.loads(line) for line in (path/folder/'history.jsonl').read_text().splitlines()))
                with np.load(path/'test/test_state.npz') as data:self.assertIn('beta',data)
                self.assertFalse((path/'configuration.json').exists())

    def test_beta_resume_is_identical(self):
        groups,tensors,profiles,grid,value=ray_fixture();value['optuna']['early_stopping_patience']=0
        with tempfile.TemporaryDirectory() as directory,patch('earthgreen.workflow.save_curves'):
            root=Path(directory);arguments=(groups,tensors,profiles,grid,value,'cpu',4,(1.,.1));kwargs=dict(validation=groups,trial=MagicMock(number=0),beta_initial=.01)
            expected,full,_,_=fit('trial',root/'full',*arguments,**kwargs)
            with patch('earthgreen.workflow.stop_requested',return_value=True):fit('trial',root/'paused',*arguments,**kwargs)
            actual,history,_,_=fit('trial',root/'paused',*arguments,**kwargs,resume=True)
            self.assertEqual(full,history)
            torch.testing.assert_close(expected.a,actual.a,rtol=0,atol=0);torch.testing.assert_close(expected.beta,actual.beta,rtol=0,atol=0)


if __name__=='__main__':unittest.main()
