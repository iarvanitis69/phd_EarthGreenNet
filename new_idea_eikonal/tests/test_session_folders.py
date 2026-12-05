"""Filesystem-only session naming/resume tests; no inversion or Optuna."""
from datetime import datetime
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from new_idea_eikonal.cli import session_folder


class FixedDatetime(datetime):
    @classmethod
    def now(cls,tz=None):return cls(2026,12,5,22,30,0,123456,tzinfo=tz)


class SessionFolderTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name)
        self.clock=patch('new_idea_eikonal.cli.datetime',FixedDatetime);self.clock.start()

    def tearDown(self):self.clock.stop();self.tmp.cleanup()

    def test_new_names_include_the_selected_method(self):
        for method in ('lsqr','lbfgsb'):
            with self.subTest(method=method),session_folder(self.root,True,method=method) as folder:
                self.assertEqual(folder.name,'2026_12_05_22_30_00_'+method.upper())
                self.assertEqual((self.root/'session_info.txt').read_text(),folder.name)
            self.assertFalse((self.root/'session_info.txt').exists())

    def test_same_session_is_reused_between_stages(self):
        with session_folder(self.root,False,verify_method='lsqr',method='lsqr') as first:pass
        with session_folder(self.root,False,method='lsqr') as following:self.assertEqual(first,following)

    def test_legacy_timestamp_and_microsecond_names_remain_usable(self):
        for name in ('2026_12_05_20_27_32','2026_12_05_20_27_32_123456'):
            with self.subTest(name=name):
                old=self.root/name;old.mkdir();marker=old/'checkpoint.npz';marker.write_bytes(b'preserve')
                (self.root/'session_info.txt').write_text(name)
                with session_folder(self.root,False,method='lsqr') as folder:self.assertEqual(folder,old)
                self.assertEqual(marker.read_bytes(),b'preserve')

    def test_new_verification_switches_method_without_mixing_sessions(self):
        with session_folder(self.root,False,verify_method='lsqr',method='lsqr') as first:pass
        with self.assertRaisesRegex(ValueError,'belongs to LSQR'):
            with session_folder(self.root,False,method='lbfgsb'):self.fail('Wrong-method session reused')
        with session_folder(self.root,False,verify_method='lbfgsb',method='lbfgsb') as second:
            self.assertNotEqual(first,second);self.assertTrue(second.name.endswith('_LBFGSB'))
        self.assertTrue(first.is_dir())

    def test_timestamp_collision_adds_microseconds_before_method(self):
        with session_folder(self.root,True,method='lsqr') as first:pass
        with session_folder(self.root,False,method='lsqr') as second:
            self.assertEqual(second.name,'2026_12_05_22_30_00_123456_LSQR')
            self.assertNotEqual(first,second)

    def test_invalid_pointer_and_method_are_rejected(self):
        (self.root/'session_info.txt').write_text('../outside_LSQR')
        with self.assertRaisesRegex(ValueError,'Invalid run timestamp'):
            with session_folder(self.root,False,method='lsqr'):pass
        with self.assertRaisesRegex(ValueError,'Session method'):
            with session_folder(self.root,False,method='../outside'):pass

    def test_verify_recovers_missing_folder_without_changing_other_runs(self):
        missing='2026_12_05_22_30_02_LSQR'
        (self.root/'session_info.txt').write_text(missing)
        other=self.root/'2026_12_05_20_27_32_LSQR';other.mkdir()
        checkpoint=other/'checkpoint.npz';checkpoint.write_bytes(b'preserve')
        with self.assertLogs('new_idea_eikonal.cli',level='WARNING'):
            with session_folder(self.root,False,verify_method='lsqr',method='lsqr') as folder:
                self.assertTrue(folder.is_dir());self.assertNotEqual(folder.name,missing)
                self.assertTrue(folder.name.endswith('_LSQR'))
                self.assertEqual((self.root/'session_info.txt').read_text(),folder.name)
        self.assertEqual(checkpoint.read_bytes(),b'preserve')

    def test_resume_missing_folder_preserves_pointer_and_does_not_create_new_run(self):
        missing='2026_12_05_22_30_02_LSQR'
        pointer=self.root/'session_info.txt';pointer.write_text(missing)
        with self.assertRaisesRegex(FileNotFoundError,'use --stage verify'):
            with session_folder(self.root,False,method='lsqr'):self.fail('Missing session silently replaced')
        self.assertEqual(pointer.read_text(),missing)
        self.assertEqual([p for p in self.root.iterdir() if p.is_dir()],[])

    def test_failed_verify_keeps_recovered_session_for_retry(self):
        (self.root/'session_info.txt').write_text('2026_12_05_22_30_02_LSQR')
        with self.assertLogs('new_idea_eikonal.cli',level='WARNING'),self.assertRaisesRegex(RuntimeError,'fake check failure'):
            with session_folder(self.root,True,verify_method='lsqr',method='lsqr') as created:
                raise RuntimeError('fake check failure')
        self.assertEqual((self.root/'session_info.txt').read_text(),created.name)
        with session_folder(self.root,False,verify_method='lsqr',method='lsqr') as resumed:
            self.assertEqual(created,resumed)

    def test_non_directory_session_path_is_not_silently_discarded(self):
        name='2026_12_05_22_30_02_LSQR'
        (self.root/name).write_bytes(b'preserve')
        (self.root/'session_info.txt').write_text(name)
        with self.assertRaisesRegex(ValueError,'not a directory'):
            with session_folder(self.root,False,verify_method='lsqr',method='lsqr'):pass
        self.assertEqual((self.root/name).read_bytes(),b'preserve')

if __name__=='__main__':unittest.main()
