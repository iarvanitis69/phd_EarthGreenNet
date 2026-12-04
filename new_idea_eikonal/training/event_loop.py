"""Only a selected event result can replace the shared model."""
import numpy as np
from ..spacetime.optuna_search import search
from .checkpoint import field_hash

def process_event(base,event,selected,events_by_id,forward,method,config,folder,search_function=search):
    before=field_hash(base)
    next_a,h,result=search_function(folder,event,np.array(base,copy=True),selected,events_by_id,forward,method,config)
    if field_hash(base)!=before:raise RuntimeError('Event search modified the caller base')
    updated={eid:value.copied() for eid,value in selected.items()};updated[event.id]=h.copied()
    return np.array(next_a,copy=True),updated,result
