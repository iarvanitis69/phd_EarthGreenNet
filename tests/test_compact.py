import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import h5py
import numpy as np
import yaml

from earthgreen.compact import load_tensor_data, physical_centers
from earthgreen.data import load_event_splits, load_rays, station_pairs
from earthgreen.__main__ import main


class CompactTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name)/'tensor_data.hd5'
        with h5py.File(self.path, 'w') as f:
            f.attrs['format'] = 'earthgreen_phase_only_inputs_v1'
            for event in ('e1', 'e2', 'v', 't'):
                group = f.create_group('events/'+event)
                for name, ids in [('A',[[0,0,0]]),('B',[[1,0,0]]),('C',[[0,0,0],[1,0,0]])]:
                    station=group.create_group(name)
                    station['voxel_id']=np.array(ids, dtype=np.int64)
                    station['voxel_depth_km']=np.full(len(ids),.5)
                    station['Lk']=np.ones(len(ids))
                for label, freqs in [('A__B',[1.,2.]),('A__C',[2.,3.,4.])]:
                    pair=group.create_group('station_pairs/'+label)
                    pair['common_accepted_freqs_of_pair']=freqs
                    pair['D_phase1']=np.exp(1j*np.arange(len(freqs)))
                    pair['D_phase2']=np.exp(-1j*np.arange(len(freqs)))
            for name, events in [('training_set',['e1','e2']),('validation_set',['v']),('test_set',['t']),('pilot_training_set',['e1'])]:
                g=f.create_group(name)
                for event in events:g[event]=f['events/'+event]
        cfg=dict(k=1, STUDY_AREA=dict(corners=dict(bottom_SW=dict(local=[0,0,0],geo=[0,0,1]),
                                                     top_SW=dict(local=[0,0,1],geo=[0,0,0]),
                                                     top_NE=dict(local=[4,4,1],geo=[0,0,0]))))
        (self.path.parent/'config.yaml').write_text(yaml.safe_dump(cfg))

    def test_splits_pair_specific_phases_and_stable_geometry(self):
        train=load_tensor_data(self.path)
        valid=load_tensor_data(self.path,set_name='validation')
        self.assertEqual(train.selected_events,['e1','e2'])
        self.assertEqual(valid.selected_events,['v'])
        self.assertEqual(train.voxel_ids,valid.voxel_ids)
        np.testing.assert_array_equal(train.voxel_depth_km,[.5,.5])
        for name in ('training','validation','test','pilot','all'):
            data=load_tensor_data(self.path,set_name=name)
            events={r.event for r in data.rays}
            count=0
            for event in events:
                pairs=list(station_pairs([r for r in data.rays if r.event==event]))
                self.assertEqual(len(pairs),2) # Never invent B__C or mix A from different pairs.
                for a,b,i,j in pairs:
                    np.testing.assert_array_equal(a.frequencies[i],b.frequencies[j])
                    self.assertIsNone(a.reference_ns) # UTC timestamps are not present in the compact contract.
                count+=len(pairs)
            self.assertEqual(count,2*len(events))
        legacy=load_rays(self.path)
        np.testing.assert_allclose(legacy[2],[[.5,.5,.5],[1.5,.5,.5]])
        self.assertEqual(sum(len(a.frequencies[i]) for event in train.selected_events
                             for a,b,i,j in station_pairs([r for r in train.rays if r.event==event])),10)
        self.assertEqual(load_event_splits(self.path)['pilot'],['e1'])

    def test_inspection_requires_no_grid_config_or_training(self):
        (self.path.parent/'config.yaml').unlink()
        with patch('sys.argv',['earthgreen',str(self.path),'--inspect','--set','test']), \
             patch('torch.optim.Adam',side_effect=AssertionError('Training forbidden')):
            main()

    def test_optuna_uses_published_splits_without_training(self):
        import torch
        from unittest.mock import MagicMock
        from earthgreen.model import EarthGreenNet
        from earthgreen.tune import main as tune_main
        dataset=load_tensor_data(self.path)
        reference=self.path.parent/'reference'
        reference.mkdir()
        model=EarthGreenNet([.1,.1],[.4,.4],[.2,.25],dataset.edges)
        torch.save(dict(model=model.state_dict(),voxel_ids=dataset.voxel_ids,
                        coordinates_km=physical_centers(dataset,self.path.parent/'config.yaml'),
                        configuration=dict(file=str(self.path),max_events=None,lr=.01)),reference/'checkpoint.pt')
        config=self.path.parent/'training.yaml'
        config.write_text(yaml.safe_dump(dict(device='cpu',optuna=dict(trials=10,epochs=200,eval_every=20,
            validation_fraction=.5,seed=999,lambda1_range=[.001,1000.],lambda2_range=[.001,10000.]))))
        output=self.path.parent/'study'
        study=MagicMock(trials=[],best_params={},best_value=0.)
        with h5py.File(self.path,'a') as f:
            f['events/t/station_pairs/A__B/D_phase1'][0]=0 # Held-out test phases must never be loaded.
        with patch('sys.argv',['tune',str(reference),'--config',str(config),'--output',str(output)]), \
             patch('earthgreen.tune.optuna.create_study',return_value=study), \
             patch('torch.optim.Adam',side_effect=AssertionError('Training forbidden')):
            tune_main()
        manifest=json.loads((output/'study_config.json').read_text())
        self.assertEqual(manifest['train_events'],['e1','e2'])
        self.assertEqual(manifest['validation_events'],['v'])
        self.assertEqual(manifest['split_policy'],'published_tensor_data')
        study.optimize.assert_called_once()

    def test_workflow_uses_published_pilot_without_fitting(self):
        from earthgreen.workflow import run
        config_path=self.path.parent/'config.yaml'
        cfg=yaml.safe_load(config_path.read_text())
        cfg['velocity_model']=dict(depth_bin_edges_km=[0.,2.],Vp=[5.])
        config_path.write_text(yaml.safe_dump(cfg))
        settings=yaml.safe_load((Path(__file__).resolve().parents[1]/'configuration.yaml').read_text())
        settings['device']='cpu'
        settings['exploration']['fraction']=1.0 # Published pilot still takes precedence.
        output=self.path.parent/'workflow'
        with patch('earthgreen.workflow.fit',side_effect=RuntimeError('stopped before fitting')), \
             patch('torch.optim.Adam',side_effect=AssertionError('Training forbidden')), \
             self.assertRaisesRegex(RuntimeError,'stopped before fitting'):
            run(self.path,output,settings,config_path,stage='exploration')
        manifest=json.loads((output/'datasets.json').read_text())
        self.assertEqual(manifest['exploration'],['e1'])
        self.assertEqual(manifest['training'],['e1','e2'])
        self.assertEqual(manifest['test'],['t'])

    def test_rejects_bad_splits_phases_and_depths(self):
        with h5py.File(self.path,'a') as f:f['validation_set/e1']=f['events/e1']
        with self.assertRaisesRegex(ValueError,'overlapping'):load_tensor_data(self.path)
        with h5py.File(self.path,'a') as f:
            del f['validation_set/e1']
            f['events/e1/station_pairs/A__B/D_phase1'][0]=0
        with self.assertRaisesRegex(ValueError,'normalized phase'):load_tensor_data(self.path)
        with h5py.File(self.path,'a') as f:
            f['events/e1/station_pairs/A__B/D_phase1'][0]=1
            f['events/v/A/voxel_depth_km'][0]=.6
        with self.assertRaisesRegex(ValueError,'Conflicting stored depth'):load_tensor_data(self.path)

    def test_rejects_invalid_frequencies_and_selection(self):
        with self.assertRaisesRegex(ValueError,'Unknown tensor set'):load_tensor_data(self.path,set_name='bad')
        with self.assertRaisesRegex(ValueError,'missing'):load_tensor_data(self.path,event_ids=['absent'])
        with h5py.File(self.path,'a') as f:
            f['events/e1/station_pairs/A__B/common_accepted_freqs_of_pair'][1]=1.
        with self.assertRaisesRegex(ValueError,'accepted frequencies'):load_tensor_data(self.path)


if __name__=='__main__':unittest.main()
