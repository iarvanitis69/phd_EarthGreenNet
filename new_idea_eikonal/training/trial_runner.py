"""Mandatory immutable event base and common spacetime across every station."""
from __future__ import annotations
import numpy as np
from ..loss.total_loss import Objective
from ..optimizers.common import optimize
from .checkpoint import field_hash

def contexts_for(event,candidate,previous,events_by_id,config):
    """Replay exclusively previously selected TRAINING events, at stored sources."""
    contexts=[(event,candidate,1.)]
    ids=sorted(eid for eid in previous if eid!=event.id)
    weight=config['loss']['previous_events_weight']
    if ids and weight:
        contexts.extend((events_by_id[eid],previous[eid],weight/len(ids)) for eid in ids)
    return contexts

def run_trial(base,event,candidate,previous,events_by_id,forward,method,config):
    before=field_hash(base);trial_a=np.array(base,dtype=float,copy=True)
    if np.shares_memory(trial_a,base):raise RuntimeError('Trial/base aliasing')
    objective=Objective(forward,contexts_for(event,candidate,previous,events_by_id,config),config)
    result=optimize(objective,trial_a,method,config)
    if field_hash(base)!=before:raise RuntimeError('Trial mutated the common event base')
    if np.shares_memory(result.a,base):raise RuntimeError('Selected field aliases the event base')
    return result
