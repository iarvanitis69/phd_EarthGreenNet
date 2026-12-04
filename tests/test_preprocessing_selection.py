"""Parent-folder selection and preflight checks must precede any output writes."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import h5py
import yaml

from eikonal_inversion.selection import (input_problems, validate_preprocessing,
                                         discover_preprocessing_runs, select_preprocessing)


def minimal_run(folder: Path) -> Path:
    folder.mkdir()
    (folder/'config.yaml').write_text(yaml.safe_dump(dict(STUDY_AREA=dict(corners={}))))
    with h5py.File(folder/'boundaries.hd5', 'w') as handle: handle.create_group('collections/boundaries/events')
    with h5py.File(folder/'voxel_info.hd5', 'w') as handle: handle.create_group('collections/voxel_info/records')
    return folder


class SelectionTests(unittest.TestCase):
    def test_discovers_valid_children_and_excludes_output_and_broken_archives(self):
        with tempfile.TemporaryDirectory() as tmp:
            parent = Path(tmp)
            first = minimal_run(parent/'2026_11_25_17_54_43')
            second = minimal_run(parent/'2026_11_28_17_39_39')
            bad = minimal_run(parent/'broken'); (bad/'boundaries.hd5').write_text('not an HDF5 file')
            (parent/'output').mkdir()
            self.assertEqual(discover_preprocessing_runs(parent), [second, first])
            self.assertTrue(input_problems(bad))

    def test_explicit_run_needs_no_display(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = minimal_run(Path(tmp)/'run')
            with patch('tkinter.Tk') as root:
                self.assertEqual(select_preprocessing(folder), folder.resolve())
                root.assert_not_called()

    def test_selecting_events_parent_opens_child_run_list(self):
        with tempfile.TemporaryDirectory() as tmp:
            parent = Path(tmp); selected = minimal_run(parent/'2026_11_25_17_54_43')
            with patch('tkinter.Tk') as root, patch('eikonal_inversion.selection._choose_run', return_value=selected) as choose:
                self.assertEqual(select_preprocessing(parent), selected)
                choose.assert_called_once_with(root.return_value, parent, [selected])
                root.return_value.destroy.assert_called_once()
            self.assertFalse((parent/'output').exists())

    def test_cancel_does_not_create_outputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            parent = Path(tmp); minimal_run(parent/'run')
            with patch('tkinter.Tk'), patch('eikonal_inversion.selection._choose_run', return_value=None):
                self.assertIsNone(select_preprocessing(parent))
            self.assertFalse((parent/'output').exists())

    def test_invalid_parent_is_rejected_before_both_workflows_create_run(self):
        from eikonal_inversion.workflow import Run as DirectRun
        from eikonal_fnn.workflow import Run as FNNRun
        with tempfile.TemporaryDirectory() as tmp:
            parent = Path(tmp)
            for run in (DirectRun, FNNRun):
                with self.assertRaisesRegex(ValueError, 'not the parent Events folder'):
                    run(parent)
            self.assertFalse((parent/'output').exists())


if __name__ == '__main__': unittest.main()
