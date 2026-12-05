"""Own configuration, validation and stable identity; never edit older YAML."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = Path(__file__).with_name('config') / 'inversion.yaml'


def load_config(path: str | Path = DEFAULT_CONFIG) -> dict:
    """Resolve repository-relative output and the existing preprocessing run."""
    c = yaml.safe_load(Path(path).read_text(encoding='utf-8'))
    c['preprocessing'] = str(Path(c['BASE_DIR']) / 'Events' / c['preprocessing_datetime'])
    c['splits_file'] = str(Path(c['preprocessing']) / c['splits_file'])
    c['output_root'] = str(ROOT / c['output_root'])
    if c['device'] != 'cpu':
        raise ValueError('This new dependency-repair solver supports CPU only; GPU is not silently emulated.')
    lo, hi = c['slowness_bounds']
    if not 0 < lo < 1 < hi or not np.isclose((lo + hi) / 2, 1, atol=1e-14):
        raise ValueError('Slowness bounds must be symmetric about S_ref so a=0 is the reference.')
    for key in ('refinement', 'cache_entries', 'max_memory_mb', 'max_relaxations_per_node'):
        if int(c['solver'][key]) != c['solver'][key] or c['solver'][key] < 1:
            raise ValueError(f'solver.{key} must be a positive integer')
    if not 0 < c['solver']['invalidation_fallback_fraction'] <= 1:
        raise ValueError('Invalid dependency fallback fraction')
    s = c['search']
    if not 1 <= s['minimum_trials'] <= s['trials'] or s['no_improvement_patience'] < 1:
        raise ValueError('Invalid trial budgets/patience')
    if not 0 <= s['minimum_relative_loss_improvement'] < 1:
        raise ValueError('Relative improvement is a fraction')
    if s['ray_a_bounds'][0] >= s['ray_a_bounds'][1]:
        raise ValueError('ray_a_bounds must be ordered')
    for key in ('revisit_spatial_fraction', 'revisit_time_fraction'):
        if not 0 < s[key] <= 1:
            raise ValueError(f'{key} must be in (0,1]')
    for key in ('max_reprocessings_per_event', 'max_queue_steps_per_event', 'max_geometry_passes'):
        if int(c['processing'][key]) != c['processing'][key] or c['processing'][key] < 1:
            raise ValueError(f'processing.{key} must be a positive integer')
    if c['processing']['affected_events_weight'] < 0:
        raise ValueError('Negative affected-events weight')
    canonical = json.dumps(c, sort_keys=True, separators=(',', ':'), allow_nan=False)
    c['config_id'] = hashlib.sha256(canonical.encode()).hexdigest()
    return c
