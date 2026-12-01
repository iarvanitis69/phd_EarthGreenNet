"""YAML run configuration; legacy JSON inputs remain readable for migration."""
import json
from pathlib import Path
import uuid

import yaml

from .strategy import strategy_config
from .architecture import architecture_name
from .dispersion import dispersion_settings


def load_training_configuration(input_file, override=None):
    """Compatibility entry point used by the standalone training commands."""
    path = Path(override) if override is not None else Path(input_file).resolve().parent/'outputs'/'configuration.yaml'
    if not path.is_file():
        raise ValueError(f'Missing EarthGreen-Net configuration: {path}. Create it or supply --config PATH.')
    return path.resolve(), read_settings(path)


def config_path(folder):
    folder=Path(folder)
    return folder/'configuration.yaml' if (folder/'configuration.yaml').is_file() else folder/'configuration.json'


def read_settings(path):
    path=Path(path)
    if path.is_dir():path=config_path(path)
    value=yaml.safe_load(path.read_text(encoding='utf-8')) if path.suffix in ('.yaml','.yml') else json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(value,dict):raise ValueError('Configuration must be a mapping')
    strategy_config(value)
    architecture_name(value)
    dispersion_settings(value)
    return value


def write_settings(folder,value):
    value['training_strategy'] = strategy_config(value)
    architecture_name(value)
    value['frequency_dependent_slowness'] = dispersion_settings(value)
    json.dumps(value,allow_nan=False)  # Reject nonfinite or unserializable values.
    yaml_text=yaml.safe_dump(value,sort_keys=False,allow_unicode=True)
    path=Path(folder)/'configuration.yaml'
    temporary=path.with_name('.'+path.name+'.'+uuid.uuid4().hex+'.tmp')
    temporary.write_text(yaml_text,encoding='utf-8');temporary.replace(path)
    (Path(folder)/'configuration.json').unlink(missing_ok=True)
