"""Load experiment controls independently of shared preprocessing settings."""
from pathlib import Path

import yaml


def load_training_configuration(input_file, override=None):
    path = Path(override) if override is not None else Path(input_file).resolve().parent / 'outputs' / 'configuration.yaml'
    if not path.is_file():
        raise ValueError(f'Missing EarthGreen-Net configuration: {path}. Create it or supply --config PATH.')
    settings = yaml.safe_load(path.read_text())
    if not isinstance(settings, dict):
        raise ValueError(f'{path}: expected a YAML mapping')
    return path.resolve(), settings
