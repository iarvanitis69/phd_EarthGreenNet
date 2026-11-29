import tempfile
import unittest
from pathlib import Path
from earthgreen.configuration import load_training_configuration


class ConfigurationTests(unittest.TestCase):
    def test_input_relative_default_and_explicit_override(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root/'outputs').mkdir()
            default = root/'outputs/configuration.yaml'
            default.write_text('lambda1: 10\nlambda2: 100\ndevice: cpu\n')
            path, settings = load_training_configuration(root/'input.hd5')
            self.assertEqual(path, default)
            self.assertEqual(settings['lambda2'], 100)
            override=root/'custom.yaml'
            override.write_text('lambda1: 2\n')
            self.assertEqual(load_training_configuration(root/'input.hd5', override)[1]['lambda1'], 2)
            default.unlink()
            with self.assertRaisesRegex(ValueError, 'Missing EarthGreen-Net'):
                load_training_configuration(root/'input.hd5')
            override.write_text('- invalid\n')
            with self.assertRaisesRegex(ValueError, 'mapping'):
                load_training_configuration(root/'input.hd5', override)
