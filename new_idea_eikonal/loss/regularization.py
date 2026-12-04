"""Unique face differences in a divided by actual center distance; prior on S."""
import numpy as np
from scipy.sparse import coo_matrix

def spatial_operator(grid):
    """Return D with rows (a_neighbor-a_cell)/distance in km; no duplicate edges."""
    indices=np.arange(np.prod(grid.shape)).reshape(grid.shape)
    rows=[];cols=[];values=[];row=0
    for axis in range(3):
        left=[slice(None)]*3;right=left.copy();left[axis]=slice(None,-1);right[axis]=slice(1,None)
        for a,b in zip(indices[tuple(left)].ravel(),indices[tuple(right)].ravel()):
            rows.extend([row,row]);cols.extend([a,b]);values.extend([-1/grid.spacing[axis],1/grid.spacing[axis]]);row+=1
    if not row:raise ValueError('Grid has no neighboring cells')
    return coo_matrix((np.asarray(values)/np.sqrt(row),(rows,cols)),shape=(row,indices.size)).tocsr()
