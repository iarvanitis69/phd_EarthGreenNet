import json
from pathlib import Path
import tempfile
import unittest

from earthgreen.configuration import read_settings,write_settings,config_path,load_training_configuration
from earthgreen.strategy import default_strategy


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


class YamlConfigurationTests(unittest.TestCase):
    def test_only_yaml_is_created_and_legacy_json_is_migrated(self):
        value=dict(seed=42,device='cpu',training_strategy=default_strategy())
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);old=root/'configuration.json'
            old.write_text(json.dumps(value))
            self.assertEqual(config_path(root),old)
            self.assertEqual(read_settings(root),value)
            write_settings(root,value)
            self.assertFalse(old.exists())
            self.assertEqual(config_path(root),root/'configuration.yaml')
            self.assertEqual(read_settings(root),value)
            self.assertEqual(sorted(p.name for p in root.iterdir()),['configuration.yaml'])


if __name__=='__main__':unittest.main()
