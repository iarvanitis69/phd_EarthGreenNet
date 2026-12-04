"""Configuration validation and stable provenance IDs."""
from __future__ import annotations
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import yaml
import numpy as np

DEFAULT_PATH=Path(__file__).parent/'config/inversion.yaml'

def load_config(path: Path=DEFAULT_PATH) -> dict:
    """Load complete explicit YAML and reject incompatible scientific policies."""
    c=yaml.safe_load(Path(path).read_text())
    if c['initial_estimates']!='boundaries':raise ValueError('Use existing boundaries event.json estimates only')
    if c['device'] not in ('cpu','gpu'):raise ValueError('device must be cpu or gpu')
    lo,hi=c['velocity_bounds']
    if not 0<lo<1<hi:raise ValueError('velocity_bounds must straddle one')
    if c['search']['revisit_policy']!='search_again_about_saved_reference':raise ValueError('Unsupported revisit policy')
    if c['evaluation']['heldout_spacetime']!='fixed_saved_reference':raise ValueError('Held-out sources must stay fixed')
    if c['lsqr']['sensitivity'] not in ('discrete','ray'):raise ValueError('Invalid LSQR sensitivity')
    positive=[c['solver']['refinement'],c['solver']['cache_entries'],c['solver']['max_memory_mb'],
              c['search']['trials'],c['optimizer']['max_iterations'],c['optimizer']['max_solves_per_trial'],
              c['optimizer']['a_bound'],c['training']['epochs'],c['rays']['step_fraction'],
              c['rays']['source_radius_cells'],c['rays']['max_steps'],c['rays']['backtracks']]
    if not np.isfinite(positive).all() or min(positive)<=0:raise ValueError('Budgets/scales must be finite positive')
    if min(c['search']['spatial_fraction'],c['search']['time_fraction'])<=0:raise ValueError('Search fractions must be positive')
    if min(c['loss'].values())<0:raise ValueError('Loss coefficients must be nonnegative')
    if c['depth_limits_km'][0]>=c['depth_limits_km'][1]:raise ValueError('Invalid depth interval')
    return deepcopy(c)

def config_id(config: dict) -> str:
    """Identify the complete numerical configuration, independent of YAML formatting."""
    return hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()
