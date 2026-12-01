import json
from copy import deepcopy
from datetime import datetime
from pathlib import Path
import tempfile
import unittest

from earthgreen.runs import TrainingRun,create_run,delete_run,training_runs
from test_runs import preprocessing


class RunActionTests(unittest.TestCase):
    def setUp(self):
        temp=tempfile.TemporaryDirectory();self.addCleanup(temp.cleanup)
        self.root=Path(temp.name);self.pre=preprocessing(self.root)
        self.template=Path(__file__).resolve().parents[1]/'configuration.yaml'
        self.base=__import__('yaml').safe_load(self.template.read_text())
        self.base['device']='cpu'
        self.now=datetime(2026,12,1,22,0,0)

    def create(self,architecture='fnn',strategy='standard'):
        value=deepcopy(self.base);value['architecture']=architecture
        value['training_strategy']['name']=strategy
        original=deepcopy(value)
        path=create_run(self.pre,self.template,settings=value,now=self.now)
        self.assertEqual(value,original)
        return path

    def test_preselection_creates_correct_prefix_and_saved_settings(self):
        standard=self.create();continuation=self.create(strategy='frequency_continuation')
        eikonal=self.create(architecture='eikonal',strategy='frequency_continuation')
        self.assertEqual(standard.name,'NN_2026-12-01_22-00-00')
        self.assertEqual(continuation.name,'FCN_2026-12-01_22-00-00')
        self.assertEqual(eikonal.name,'EIKONAL_2026-12-01_22-00-00')
        self.assertEqual(set(training_runs(self.pre)),{standard,continuation,eikonal})
        self.assertEqual(TrainingRun(continuation).settings['training_strategy']['name'],'frequency_continuation')
        self.assertEqual(TrainingRun(eikonal).settings['architecture'],'eikonal')

    def test_deletion_preserves_preprocessing_and_other_runs(self):
        first=self.create();second=self.create(strategy='frequency_continuation')
        protected={p:p.read_bytes() for p in (self.pre/'tensor_data.hd5',self.pre/'config.yaml',second/'configuration.yaml',second/'run.json')}
        (first/'checkpoint.pt').write_bytes(b'test result')
        # A link in the run is removed; its external target must remain intact.
        (first/'linked_input.hd5').symlink_to(self.pre/'tensor_data.hd5')
        delete_run(self.pre,first)
        self.assertFalse(first.exists());self.assertEqual(training_runs(self.pre),[second])
        self.assertEqual(protected,{p:p.read_bytes() for p in protected})

    def test_active_lock_and_running_manifest_prevent_deletion(self):
        path=self.create();run=TrainingRun(path)
        with run.lock():
            with self.assertRaisesRegex(ValueError,'active'):delete_run(self.pre,path)
        self.assertTrue(path.is_dir())
        manifest=json.loads((path/'run.json').read_text());manifest['steps']['pilot']={'status':'running'}
        (path/'run.json').write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ValueError,'running'):delete_run(self.pre,path)
        self.assertTrue(path.is_dir())

    def test_wrong_parent_and_symlink_are_rejected(self):
        path=self.create()
        for target in (self.pre,self.pre/'output',self.pre/'tensor_data.hd5'):
            with self.assertRaises(ValueError):delete_run(self.pre,target)
        link=self.pre/'output/NN_2026-12-02_22-00-00';link.symlink_to(path,target_is_directory=True)
        with self.assertRaises(ValueError):delete_run(self.pre,link)
        self.assertTrue(path.is_dir())
        other=preprocessing(self.root,name='2026-12-02_10-30-00')
        with self.assertRaises(ValueError):delete_run(other,path)
        self.assertTrue(path.is_dir())

    def test_unstarted_model_change_has_consistent_destination(self):
        original=self.create();run=TrainingRun(original)
        value=deepcopy(run.settings);value['training_strategy']['name']='frequency_continuation'
        run.save_configuration(json.dumps(value))
        target=TrainingRun(original).model_destination()
        self.assertTrue(target.name.startswith('FCN_'))
        self.assertFalse(original.exists())
        self.assertEqual(TrainingRun(target).manifest['steps'],{})


if __name__=='__main__':unittest.main()
