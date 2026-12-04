"""Settings for eikonal_fnn.py; physical settings remain shared with inversion."""
from __future__ import annotations

from pathlib import Path
import yaml
from eikonal_inversion.config import merge

CONFIG_PATH = Path(__file__).with_name('eikonal_fnn.yaml')
DEFAULTS = dict(
    inversion_config='../eikonal_inversion/eikonal_inversion.yaml', baseline_run=None, device='cpu', seed=42,
    torch_threads=1, hidden_layers=[128, 128, 128], activation='tanh',
    learning_rate=.001, epochs=200, lambda1=1., lambda2=.1,
    optuna=dict(enabled=False, trials=20, epochs=100,
                learning_rate_min=1e-4, learning_rate_max=1e-2,
                widths=[64, 128, 256], depths=[2, 3, 4],
                activations=['tanh'], tune_regularization=False,
                lambda1_min=1e-8, lambda1_max=1e2, lambda2_min=1e-8, lambda2_max=1e2))


def load_config(path: Path | None = None) -> dict:
    values = yaml.safe_load((path or CONFIG_PATH).read_text(encoding='utf-8')) or {}
    config = merge(DEFAULTS, values)
    config['device'] = str(config['device']).lower()
    if config['device'] not in ('cpu', 'gpu'):
        raise ValueError('FNN device must be cpu or gpu.')
    if config['activation'] not in ('tanh', 'relu', 'silu'):
        raise ValueError('Supported FNN activations: tanh, relu, silu.')
    if (not config['hidden_layers'] or any(type(n) is not int or n < 1 for n in config['hidden_layers'])
            or config['epochs'] < 1 or config['learning_rate'] <= 0 or config['torch_threads'] < 1
            or min(config['lambda1'], config['lambda2']) < 0):
        raise ValueError('Invalid FNN architecture, optimizer or regularization settings.')
    tuning = config['optuna']
    if (tuning['trials'] < 1 or tuning['epochs'] < 1
            or not 0 < tuning['learning_rate_min'] < tuning['learning_rate_max']
            or not tuning['widths'] or not tuning['depths']
            or any(type(n) is not int or n < 1 for n in tuning['widths']+tuning['depths'])
            or not tuning['activations'] or any(a not in ('tanh', 'relu', 'silu') for a in tuning['activations'])):
        raise ValueError('Invalid FNN Optuna search space.')
    for name in ('lambda1', 'lambda2'):
        if not 0 < tuning[name+'_min'] < tuning[name+'_max']:
            raise ValueError(f'Invalid {name} search bounds.')
    return config
