"""Atomic state; checkpoint boundaries are completed trials and selected events."""
from __future__ import annotations
import hashlib
import json
import os
from pathlib import Path
import numpy as np

def default(value):
    if isinstance(value,np.ndarray):return value.tolist()
    if isinstance(value,np.generic):return value.item()
    if isinstance(value,Path):return str(value)
    raise TypeError(type(value).__name__)

def atomic_json(path: Path,value):
    temporary=path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value,indent=2,ensure_ascii=False,default=default)+'\n')
    os.replace(temporary,path)

def field_hash(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()

def save(path: Path,a,state: dict,**arrays):
    """One atomic file commits field, cursor, chosen sources and random state together."""
    temporary=path.with_suffix('.tmp.npz')
    np.savez_compressed(temporary,a=np.asarray(a).copy(),state=json.dumps(state,default=default),**arrays)
    os.replace(temporary,path)

def load(path: Path):
    with np.load(path,allow_pickle=False) as data:return data['a'].copy(),json.loads(str(data['state']))
