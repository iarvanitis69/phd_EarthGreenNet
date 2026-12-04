"""Identical bounded sigmoid parametrization in both optimization kernels."""
import numpy as np
from scipy.special import expit, logit
from eikonal_inversion.data import Grid

def fields(a: np.ndarray, grid: Grid) -> tuple[np.ndarray,np.ndarray]:
    """Return S and dS/da, including the asymmetric velocity-derived bounds."""
    a=np.asarray(a,dtype=float).reshape(grid.shape)
    p=expit(a);span=grid.maximum-grid.minimum
    return grid.minimum+span*p,span*p*(1-p)

def from_slowness(slowness: np.ndarray, grid: Grid) -> np.ndarray:
    """Convert an interior bounded S field to a; reject silent bound violations."""
    p=(slowness-grid.minimum)/(grid.maximum-grid.minimum)
    if not ((p>0)&(p<1)).all():raise ValueError('S must be strictly inside the physical bounds')
    return logit(p)
