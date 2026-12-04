"""Weighted P arrival residuals; all stations share the same event spacetime."""
import numpy as np

def residual(event,predicted):
    if predicted.shape!=event.observed.shape:raise ValueError('Every station must contribute exactly once')
    weights=np.asarray(event.weights,dtype=float)
    if not np.isfinite(weights).all() or (weights<=0).any():raise ValueError('Positive station weights required')
    return predicted-event.observed,np.sqrt(weights/weights.sum())
