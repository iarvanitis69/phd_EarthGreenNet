"""Orthonormal event contrasts and shared SVD regularization."""
import time

import numpy as np
from scipy import sparse
from scipy.linalg import helmert
from scipy.optimize import lsq_linear

from ..svd_inversion import Inversion


def contrasts(values):
    """For iid equal-variance station errors, H Hᵀ=I and H 1=0."""
    h = helmert(values.shape[1])
    return np.einsum('rs,es...->er...',h,values).reshape(-1,*values.shape[2:])


def factor(matrix):
    start = time.perf_counter()
    inversion = Inversion(sparse.csr_matrix(matrix),np.zeros(matrix.shape[1]),128)
    return inversion,time.perf_counter()-start


def update(inversion, residual, cutoff, damping):
    # Reuse the repository SVD on a delta around zero, with the nonlinear
    # prediction already removed in observation space.
    fit = inversion.estimate(residual[:,None],cutoff,damping,0.)
    return fit['delta'][:,0],fit


def bounded_update(matrix, residual, model, reference, relative_box, damping):
    lower, upper = reference*(1-relative_box)-model,reference*(1+relative_box)-model
    if damping:
        target = np.r_[residual,np.zeros(len(model))]
        equations = np.vstack((matrix,damping*np.eye(len(model))))
    else:
        equations,target = matrix,residual
    fit = lsq_linear(equations,target,bounds=(lower,upper),tol=1e-10)
    if not fit.success:
        raise RuntimeError(f'bounded least squares: {fit.message}')
    return fit.x
