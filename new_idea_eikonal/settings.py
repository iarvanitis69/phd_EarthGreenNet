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
    if 'preprocessing_datetime' in c:
        run = Path(c['BASE_DIR']).expanduser() / 'Events' / c['preprocessing_datetime']
        c['preprocessing'] = str(run)
        c['splits_file'] = str(run / c['splits_file'])
    if c['initial_estimates']!='boundaries':raise ValueError('Use existing boundaries event.json estimates only')
    if c['device'] not in ('cpu','gpu'):raise ValueError('device must be cpu or gpu')
    lo,hi=c['velocity_bounds']
    if not 0<lo<1<hi:raise ValueError('velocity_bounds must straddle one')
    if c['search']['revisit_policy']!='search_again_about_saved_reference':raise ValueError('Unsupported revisit policy')
    if c['evaluation']['heldout_spacetime']!='fixed_saved_reference':raise ValueError('Held-out sources must stay fixed')
    if c['lsqr']['sensitivity'] not in ('discrete','ray'):raise ValueError('Invalid LSQR sensitivity')
    selected=c['training'].get('pilot_event_id')
    if selected is not None and (not isinstance(selected,str) or not selected.strip() or c['training']['pilot_events']!=1):
        raise ValueError('pilot_event_id must be a nonempty ID with pilot_events: 1')
    validation_count=c['training']['pilot_validation_events']
    if type(validation_count) is not int or validation_count<0 or (validation_count==0 and selected is None):
        raise ValueError('Zero pilot_validation_events requires an explicit single pilot_event_id')
    positive=[c['solver']['refinement'],c['solver']['cache_entries'],c['solver']['max_memory_mb'],
              c['search']['trials'],c['optimizer']['max_iterations'],c['optimizer']['max_solves_per_trial'],
              c['optimizer']['a_bound'],c['training']['epochs'],c['rays']['step_fraction'],
              c['rays']['source_radius_cells'],c['rays']['max_steps'],c['rays']['backtracks']]
    if not np.isfinite(positive).all() or min(positive)<=0:raise ValueError('Budgets/scales must be finite positive')
    maximum=c['search']['trials'];minimum=c['search'].get('minimum_trials',1)
    if type(maximum) is not int or type(minimum) is not int or not 1<=minimum<=maximum:
        raise ValueError('Require integer 1 <= minimum_trials <= search.trials')
    synthetic_maximum=c['verification']['synthetic_trials']
    if type(synthetic_maximum) is not int or synthetic_maximum<minimum:
        raise ValueError('verification.synthetic_trials must be an integer >= search.minimum_trials')
    patience = c['search'].get('no_improvement_patience')
    if patience is not None and (type(patience) is not int or patience < 1):
        raise ValueError('no_improvement_patience must be a positive integer')
    improvement = c['search'].get('minimum_loss_improvement', 0.)
    if not np.isfinite(improvement) or improvement < 0:
        raise ValueError('minimum_loss_improvement must be finite and nonnegative')
    relative=c['search'].get('minimum_relative_loss_improvement',0.)
    if not np.isfinite(relative) or not 0<=relative<=1:
        raise ValueError('minimum_relative_loss_improvement must be a finite fraction between 0 and 1')
    for target in (c['search'].get('target_loss'), c['verification'].get('synthetic_target_loss')):
        if target is not None and (not np.isfinite(target) or target < 0):
            raise ValueError('Loss targets must be finite and nonnegative')
    radius = c['search'].get('radius_km')
    if radius is not None and (not np.isfinite(radius) or radius <= 0):
        raise ValueError('radius_km must be finite and positive')
    window = c['search'].get('time_offsets_seconds')
    if window is not None:
        if len(window) != 2 or not np.isfinite(window).all() or not window[0] <= 0 <= window[1] or window[0] == window[1]:
            raise ValueError('time_offsets_seconds must be two finite offsets spanning the initial time')
    for configured, fraction in ((radius, 'spatial_fraction'), (window, 'time_fraction')):
        if configured is None and (not np.isfinite(c['search'][fraction]) or c['search'][fraction] <= 0):
            raise ValueError(f'{fraction} must be finite and positive')
    if min(c['loss'].values())<0:raise ValueError('Loss coefficients must be nonnegative')
    if c['depth_limits_km'][0]>=c['depth_limits_km'][1]:raise ValueError('Invalid depth interval')
    return deepcopy(c)

def config_id(config: dict) -> str:
    """Identify the complete numerical configuration, independent of YAML formatting."""
    return hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()
