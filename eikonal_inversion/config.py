"""Independent YAML configuration; existing FNN configuration is never changed."""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import yaml

DEFAULTS = {
    'seed': 42,
    'device': 'cpu',
    'reference_velocity_model': 'velocity_model_valianatos',
    'bounds': {'minimum_factor': .8, 'maximum_factor': 1.2},
    'arrival_weighting': 'events',
    'distance_weighted_spatial': False,
    'max_pick_spread_seconds': 3600.,
    'pilot_fraction': .1,
    'solver': {'refinement': 1, 'workers': 1, 'memory_budget_mb': 1024,
               'source_mode': 'auto', 'reciprocity_absolute_tolerance_s': 1e-6,
               'reciprocity_relative_tolerance': 1e-6},
    'verification': {'gradient_relative_tolerance': 1e-4, 'gradient_absolute_tolerance': 1e-8,
                     'homogeneous_relative_tolerance': .10, 'synthetic_iterations': 35,
                     'synthetic_noise_s': .001, 'minimum_synthetic_loss_reduction': .5,
                     'minimum_synthetic_model_improvement': 0.,
                     'synthetic_lambda1': 1e-5, 'synthetic_lambda2': 1e-4},
    'optimizer': {'method': 'L-BFGS-B', 'ftol': 1e-10, 'gtol': 1e-7,
                  'max_line_search': 30, 'validation_every': 5},
    'pilot': {'max_iterations': 40},
    'optuna': {'trials': 20, 'max_iterations': 100,
               'lambda1_min': 1e-8, 'lambda1_max': 1e2,
               'lambda2_min': 1e-8, 'lambda2_max': 1e2},
    'training': {'max_iterations': 200},
    'diagnostics': {'sensitivity_probes': 8, 'bound_sigmoid_threshold': .01},
}

PROJECT_CONFIG = Path(__file__).with_name('eikonal_inversion.yaml')


def merge(base: dict, overrides: dict) -> dict:
    result = deepcopy(base)
    for key, value in overrides.items():
        # Optional execution-only setting. Do not inject it into old run
        # snapshots: their input signatures and checkpoint compatibility remain
        # unchanged; the CUDA backend supplies the same implicit default.
        if key == 'gpu_batch_size' and key not in base and {'refinement', 'workers', 'memory_budget_mb'} <= base.keys():
            if type(value) is not int or value < 1:
                raise ValueError('solver.gpu_batch_size must be a positive integer.')
            result[key] = value
            continue
        if key not in base:
            raise ValueError(f'Unknown inversion configuration key: {key}')
        if isinstance(base[key], dict):
            if not isinstance(value, dict):
                raise ValueError(f'Configuration section must be a mapping: {key}')
            result[key] = merge(base[key], value)
        else:
            result[key] = value
    return result


def load_config(path: Path | None) -> dict:
    source = path or PROJECT_CONFIG
    contents = yaml.safe_load(source.read_text(encoding='utf-8')) or {}
    # Legacy run snapshots used a nested section in the shared config.yaml.
    # New configurations are standalone mappings in eikonal_inversion.yaml.
    result = merge(DEFAULTS, contents['eikonal_inversion'] if 'eikonal_inversion' in contents else contents)
    result['device'] = str(result['device']).lower()
    if result['device'] not in ('cpu', 'gpu'):
        raise ValueError('device must be cpu or gpu.')
    if result['optimizer']['method'] not in ('L-BFGS', 'L-BFGS-B'):
        raise ValueError('Only L-BFGS / L-BFGS-B is supported.')
    for section, key in [('pilot', 'max_iterations'), ('training', 'max_iterations'),
                         ('optuna', 'trials'), ('optuna', 'max_iterations'),
                         ('solver', 'workers'), ('solver', 'refinement'),
                         ('optimizer', 'validation_every'), ('diagnostics', 'sensitivity_probes'),
                         ('verification', 'synthetic_iterations')]:
        value = result[section][key]
        if not isinstance(value, int) or value < 1:
            raise ValueError(f'{section}.{key} must be a positive integer.')
    for name in ('lambda1', 'lambda2'):
        if not 0 < result['optuna'][name+'_min'] < result['optuna'][name+'_max']:
            raise ValueError(f'Invalid logarithmic {name} search bounds.')
    if result['solver']['source_mode'] not in ('auto', 'events', 'stations'):
        raise ValueError('source_mode must be auto, events or stations.')
    return result
