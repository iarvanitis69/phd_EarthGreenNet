"""Sparse geometric ray-length approximation, distinct from the exact discrete J."""
import numpy as np
from scipy.sparse import csr_matrix
from ..forward.ray_tracing import trace,voxel_lengths

def ray_matrix(forward,tape,event,hypothesis,settings):
    rows=[];cols=[];values=[];paths=[]
    # Diagnostic CPU tracing needs one transfer per field, not one per station.
    times=tape.times if forward.solver.device=='cpu' else tape.times.cpu().numpy()
    for row,receiver in enumerate(event.receivers):
        path=trace(forward,tape,hypothesis.xyz,receiver,settings,times=times);paths.append(path)
        lengths=voxel_lengths(path,forward.grid).ravel();indices=np.flatnonzero(lengths)
        rows.extend([row]*len(indices));cols.extend(indices);values.extend(lengths[indices])
    return csr_matrix((values,(rows,cols)),shape=(len(event.stations),int(np.prod(forward.grid.shape)))),paths
