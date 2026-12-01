import json
from datetime import datetime
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import h5py
import numpy as np
import torch
import yaml

from earthgreen.eikonal import solve,sample,nodal_slowness,EikonalEarthGreenNet
from earthgreen.eikonal_data import Geometry,load_eikonal
from earthgreen.model import cross_loss
from earthgreen.workflow import prepare_observations,fit
from earthgreen.tune import event_cross


def preprocessing(root):
    from test_runs import preprocessing as old
    folder=old(root)
    with h5py.File(folder/'tensor_data.hd5','r+') as archive:
        for name,event in archive['events'].items():
            event['source_xyz_km']=[.3,1.3,.25]
            for station,x in [('A',2.2),('B',3.3)]:
                event[station]['station_xyz_km']=[x,2.4,.75]
                # Deliberately invalid legacy geometry: the new reader must never use it.
                del event[station]['Lk'];del event[station]['voxel_id'];del event[station]['voxel_depth_km']
            phase=np.exp(1j*(.7 if name=='a' else -.4))
            event['station_pairs/A__B/D_phase2'][...]=[phase]
    return folder


def settings():
    value=yaml.safe_load((Path(__file__).resolve().parents[1]/'configuration.yaml').read_text())
    value['device']='cpu'
    value['architecture']='eikonal'
    value['exploration']['epochs']=2
    value['optuna'].update(epochs=3,trials=1,early_stopping_patience=0)
    return value


class SolverTests(unittest.TestCase):
    def test_constant_medium_converges_and_point_source_is_zero(self):
        source=np.array([.13,.21,.17]);receiver=np.array([.82,.77,.88])
        exact=np.linalg.norm(source-receiver)*.2;errors=[]
        for n in (4,8,16):
            s=torch.full((n,n,n),.2,dtype=torch.float64)
            time=sample(solve(s,source,[0,0,0],[1/n]*3),receiver,[0,0,0],[1/n]*3)
            errors.append(abs(float(time)-exact))
        self.assertGreater(errors[0],errors[1]);self.assertGreater(errors[1],errors[2])
        self.assertLess(errors[-1]/exact,.08)
        field=solve(torch.ones((3,3,3),dtype=torch.float64)*.2,[0,0,0],[0,0,0],[1,1,1])
        self.assertEqual(float(field[0,0,0]),0.)

    def test_godunov_equation_residual_away_from_source_cell(self):
        rng=np.random.default_rng(42);s=torch.tensor(rng.uniform(.15,.3,(5,4,3)),dtype=torch.float64)
        h=np.array([.3,.4,.5]);source=np.array([.05,.08,.12])
        field=solve(s,source,[0,0,0],h).numpy();nodal=nodal_slowness(s).numpy()
        for index in np.ndindex(field.shape):
            if all(x<=1 for x in index):continue
            squared=0.
            for axis in range(3):
                values=[]
                for step in (-1,1):
                    other=list(index);other[axis]+=step
                    if 0<=other[axis]<field.shape[axis]:values.append(field[tuple(other)])
                squared+=(max(0.,field[index]-min(values))/h[axis])**2
            self.assertAlmostEqual(squared,nodal[index]**2,places=11)

    def test_discrete_adjoint_matches_finite_differences(self):
        rng=np.random.default_rng(12)
        s=torch.tensor(rng.uniform(.15,.25,(3,3,2)),dtype=torch.float64,requires_grad=True)
        def times(x):
            field=solve(x,[.21,.32,.43],[0,0,0],[1,1,1])
            return torch.stack([sample(field,p,[0,0,0],[1,1,1]) for p in ([2.1,2.25,1.22],[.8,2.9,.7])])
        self.assertTrue(torch.autograd.gradcheck(times,(s,),eps=1e-6,atol=2e-6,rtol=2e-4))
        result=times(s).sum();gradient=torch.autograd.grad(result,s)[0]
        self.assertTrue(torch.isfinite(gradient).all());self.assertGreater(float(gradient.norm()),0)
        self.assertAlmostEqual(float((gradient*s).sum()),float(result),places=11)

    def test_refraction_agrees_with_two_layer_snell_solution_under_refinement(self):
        source=np.array([.1,.5,.1]);receiver=np.array([.9,.5,.9])
        def objective(q):return .4*np.hypot(q-.1,.4)+.2*np.hypot(.9-q,.4)
        low,high=.1,.9
        for _ in range(60):
            q=(low+high)/2
            derivative=.4*(q-.1)/np.hypot(q-.1,.4)-.2*(.9-q)/np.hypot(.9-q,.4)
            if derivative>0:high=q
            else:low=q
        exact=objective((low+high)/2);errors=[]
        for n in (8,16):
            s=torch.empty((n,n,n),dtype=torch.float64);s[:,:,:n//2]=.4;s[:,:,n//2:]=.2
            actual=sample(solve(s,source,[0,0,0],[1/n]*3),receiver,[0,0,0],[1/n]*3)
            errors.append(abs(float(actual)-exact))
        self.assertLess(errors[1],errors[0]);self.assertLess(errors[1]/exact,.12)


class EikonalIntegrationTests(unittest.TestCase):
    def test_ray_free_reader_complete_shared_grid_and_loss_gradients(self):
        with tempfile.TemporaryDirectory() as directory:
            folder=preprocessing(Path(directory));source=folder/'tensor_data.hd5'
            observations,ids,xyz,edges,geometry=load_eikonal(source,['a'],folder/'config.yaml',settings())
            self.assertEqual(len(ids),16);self.assertEqual(geometry.shape,(4,4,1))
            self.assertTrue(all(not hasattr(o,'lengths') and not hasattr(o,'indices') for o in observations))
            self.assertTrue(all(o.event=='a' for o in observations))
            groups,tensors=prepare_observations(observations,['a'],'cpu')
            profiles=tuple(np.full(16,v) for v in (.1,.3,.2))
            model=EikonalEarthGreenNet(profiles,edges,geometry)
            self.assertEqual(model.a.shape,(4,4,1));self.assertEqual(model().shape,(4,4,1))
            self.assertTrue(torch.all(model.slowness()>.1));self.assertTrue(torch.all(model.slowness()<.3))
            loss=event_cross(model,groups['a'],tensors)
            self.assertEqual(model.solve_count,1)
            gradient=torch.autograd.grad(loss,model.a)[0]
            self.assertTrue(torch.isfinite(gradient).all());self.assertGreater(float(gradient.norm()),1e-6)
            direction=torch.randn_like(model.a);direction/=direction.norm();original=model.a.detach().clone()
            epsilon=1e-5;values=[]
            with torch.no_grad():
                for sign in (-1,1):
                    model.a.copy_(original+sign*epsilon*direction)
                    values.append(float(event_cross(model,groups['a'],tensors)))
                model.a.copy_(original)
            self.assertAlmostEqual(float((gradient*direction).sum()),(values[1]-values[0])/(2*epsilon),places=7)
            with torch.no_grad():model.a.add_(.1)
            self.assertNotEqual(float(event_cross(model,groups['a'],tensors)),float(loss.detach()))
            spatial,prior=model.regularization();s=model.slowness().flatten()
            torch.testing.assert_close(spatial,(s[model.edges[:,0]]-s[model.edges[:,1]]).square().mean())
            torch.testing.assert_close(prior,(s-model.s_ref).square().mean())

    def test_missing_coordinates_and_outside_domain_fail_without_using_rays(self):
        with tempfile.TemporaryDirectory() as directory:
            folder=preprocessing(Path(directory));source=folder/'tensor_data.hd5'
            with h5py.File(source,'r+') as f:del f['events/a/source_xyz_km']
            with self.assertRaisesRegex(ValueError,'source_xyz_km'):load_eikonal(source,['a'],folder/'config.yaml',settings())
            with h5py.File(source,'r+') as f:f['events/a/source_xyz_km']=[10,1,.5]
            with self.assertRaisesRegex(ValueError,'outside Eikonal domain'):load_eikonal(source,['a'],folder/'config.yaml',settings())

    def test_managed_five_stage_run_and_architecture_output_folder(self):
        from earthgreen.runs import TrainingRun,create_run,training_runs,STEPS
        with tempfile.TemporaryDirectory() as directory,patch('earthgreen.workflow.save_curves'):
            root=Path(directory);pre=preprocessing(root);template=root/'eikonal.yaml'
            template.write_text(yaml.safe_dump(settings()))
            path=create_run(pre,template,now=datetime(2026,12,1,22,0,0))
            self.assertEqual(path.name,'EIKONAL_2026-12-01_22-00-00')
            for step in STEPS:TrainingRun(path).execute(step)
            self.assertEqual(training_runs(pre),[path])
            self.assertTrue(all(s['valid'] for s in TrainingRun(path).statuses().values()))
            manifest=json.loads((path/'datasets.json').read_text())
            self.assertEqual((manifest['training'],manifest['validation'],manifest['test']),(['a'],['b'],['c']))
            cp=torch.load(path/'training/checkpoint.pt',weights_only=False)
            self.assertEqual(cp['model']['a'].shape,(4,4,1))
            self.assertEqual(cp['training_events'],['a'])
            with np.load(path/'training/final_state.npz') as data:
                self.assertEqual(data['a_grid'].shape,(4,4,1));self.assertEqual(len(data['a']),16)
            self.assertFalse(list(path.rglob('*.hd5')))

    def test_new_gui_run_gets_eikonal_destination_only_when_launched(self):
        from earthgreen.runs import TrainingRun,create_run
        from test_runs import preprocessing as standard_pre
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);pre=standard_pre(root);template=root/'template.yaml'
            value=settings();value['architecture']='fnn';template.write_text(yaml.safe_dump(value))
            original=create_run(pre,template,now=datetime(2026,12,1,22,0,0));run=TrainingRun(original)
            value=dict(run.settings,architecture='eikonal');run.save_configuration(yaml.safe_dump(value))
            destination=TrainingRun(original).eikonal_destination()
            self.assertTrue(destination.name.startswith('EIKONAL_'));self.assertFalse(original.exists())
            self.assertEqual(TrainingRun(destination).manifest['steps'],{})

    def test_eikonal_continuation_resume_keeps_exact_parameters(self):
        from unittest.mock import MagicMock
        with tempfile.TemporaryDirectory() as directory,patch('earthgreen.workflow.save_curves'):
            root=Path(directory);pre=preprocessing(root);value=settings()
            value['training_strategy']['name']='frequency_continuation'
            for row in value['training_strategy']['stages']:row['epochs']=1
            obs,ids,xyz,edges,geometry=load_eikonal(pre/'tensor_data.hd5',['a','b'],pre/'config.yaml',value)
            from earthgreen.profiles import velocity_slowness
            profiles,_=velocity_slowness(pre/'config.yaml',xyz[:,2])
            groups,tensors=prepare_observations(obs,['a','b'],'cpu')
            arguments=({'a':groups['a']},tensors,profiles,(ids,xyz,edges),value,'cpu',5,(1.,.1))
            options=dict(validation={'b':groups['b']},trial=MagicMock(number=0),geometry=geometry)
            expected,full_history,_,_=fit('trial',root/'full',*arguments,**options)
            with patch('earthgreen.workflow.stop_requested',return_value=True):
                fit('trial',root/'paused',*arguments,**options)
            actual,history,_,_=fit('trial',root/'paused',*arguments,**options,resume=True)
            self.assertEqual(full_history,history)
            torch.testing.assert_close(expected.a,actual.a,rtol=0,atol=0)
            self.assertEqual(history[-1]['frequency_substage'],5)
            a=torch.load(root/'full/checkpoint.pt',weights_only=False)
            b=torch.load(root/'paused/checkpoint.pt',weights_only=False)
            self.assertEqual(a['scheduler'],b['scheduler'])
            for key in a['optimizer']['state'][0]:
                torch.testing.assert_close(a['optimizer']['state'][0][key],b['optimizer']['state'][0][key],rtol=0,atol=0)


if __name__=='__main__':unittest.main()
