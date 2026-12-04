"""Common spacetime type; reference estimates are read only from boundaries.hd5.

The legacy filename follows the requested folder sketch; no HypoInverse is run.
"""
from __future__ import annotations
from dataclasses import dataclass
from datetime import datetime
import numpy as np

def utc(value: str) -> datetime:
    """Require absolute UTC, preserving microsecond datetime subtraction."""
    d=datetime.fromisoformat(value.replace('Z','+00:00'))
    if d.utcoffset() is None or d.utcoffset().total_seconds()!=0:raise ValueError('An absolute UTC timestamp is required')
    return d

@dataclass(frozen=True)
class Hypothesis:
    xyz: np.ndarray
    t0: float  # seconds relative to this event's UTC anchor

    def copied(self) -> 'Hypothesis':
        return Hypothesis(np.asarray(self.xyz).copy(),float(self.t0))

