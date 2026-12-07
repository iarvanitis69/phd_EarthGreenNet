"""Independent 3D constant-density acoustic pressure validation."""
import ctypes
from itertools import product
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
from scipy.signal import hilbert
from .model import Paths, predict


def propagate(native, grid, model, source, receivers, frequency, duration, dx):
    padding = int(np.ceil(12/dx))
    shape = np.ceil(grid.spacing*np.array(grid.shape)/dx).astype(int) + 1 + 2*padding
    rows = np.indices(shape, sparse=True)
    mesh = [np.clip(np.floor((idx-padding)*dx/cell).astype(int),0,count-1)
            for idx,cell,count in zip(rows,grid.spacing,grid.shape)]
    slow=model.reshape(grid.shape)[tuple(mesh)]
    dt=.42*dx*slow.min()/np.sqrt(3)
    courant=np.ascontiguousarray((dt/dx/slow)**2,dtype='f4')
    boundary=np.maximum.reduce(np.broadcast_arrays(*[
        np.clip((padding-np.minimum(idx,count-1-idx))/padding,0,1)**2
        for idx,count in zip(rows,shape)]))
    loss=np.ascontiguousarray(.28*boundary,dtype='f4')
    q=(np.vstack((source,receivers))-grid.origin)/dx+padding
    base=np.floor(q).astype(int)
    delta=q-base
    offsets=np.array(list(product((0,1),repeat=3)))
    ids=np.ascontiguousarray(np.ravel_multi_index((base[:,None]+offsets).transpose(2,0,1),shape),dtype='i4')
    w=np.ascontiguousarray(np.prod(np.where(offsets,delta[:,None],1-delta[:,None]),axis=2),dtype='f4')
    t=dt*(np.arange(np.ceil(duration/dt),dtype=float)+1)
    center=2.7/frequency
    x=t-center
    sigma=.55/frequency
    pulse=np.ascontiguousarray(np.cos(2*np.pi*frequency*x)*np.exp(-.5*(x/sigma)**2),dtype='f4')
    traces=np.empty((len(t),len(receivers)),dtype='f4')
    native(*map(int,shape),len(t),len(receivers),courant,loss,pulse,ids,w,traces)
    if not np.isfinite(traces).all():
        raise ValueError('Nonfinite pressure')
    return t-center,traces,dt


def independent_wave(group,grid,engine,ref,truth,points,stations,pairs,origin,output):
    from .run import csv_rows,run_fit
    frequency=.32
    engine=Paths(grid,frequency)
    base=predict(engine,truth,points,stations,pairs)
    duration=max(max(t) for t in base[4])+8/frequency
    picks=[]
    with TemporaryDirectory() as tmp:
        binary=Path(tmp)/'wave.so'
        subprocess.run(['c++','-O3','-fPIC','-shared','-fopenmp',
                        str(Path(__file__).with_name('acoustic.cpp')),'-o',str(binary)],check=True)
        native=ctypes.CDLL(str(binary)).propagate
        fp=np.ctypeslib.ndpointer(dtype=np.float32,flags='C_CONTIGUOUS')
        ids=np.ctypeslib.ndpointer(dtype=np.int32,flags='C_CONTIGUOUS')
        native.argtypes=[ctypes.c_int]*5+[fp,fp,fp,ids,fp,fp]
        native.restype=None
        for dx in (1.,.8,.625):
            selected=[]
            mesh=group.create_group(f'dx_{dx}')
            for e in range(len(points)):
                r=pairs[pairs[:,0]==e,1]
                time,traces,dt=propagate(native,grid,truth,points[e],stations[r],frequency,duration,dx)
                envelope=abs(hilbert(traces.astype(float),axis=0))
                local=mesh.create_group(str(e))
                local['traces']=traces
                local['sample_time_s']=time
                local.attrs['dt_s']=dt
                for j,k in enumerate(r):
                    # Fixed window around a generous observed distance range, independent of graph arrivals.
                    distance=np.linalg.norm(points[e]-stations[k])
                    valid=np.flatnonzero((time>max(0,distance/8-1/frequency)) &
                                         (time<distance/3+3/frequency))
                    i=valid[np.argmax(envelope[valid,j])]
                    y0,y1,y2=envelope[i-1:i+2,j]
                    peak=time[i]+.5*dt*(y0-y2)/(y0-2*y1+y2)
                    selected.append(peak)
            picks.append(np.asarray(selected))
            mesh['peak_s']=selected
    # Integration of the source pulse in the forced acoustic PDE can introduce a
    # common clock delay. The same per-event intercept as in the other phases is used.
    target=picks[-1]+origin[pairs[:,0]]
    group['peak_grid_difference_s']=np.diff(picks,axis=0)
    row,_=run_fit(group.create_group('fit'),engine,ref,truth,points,points,stations,pairs,target,origin[:len(points)])
    row['mesh_peak_rms_difference_coarse_ms']=1000*np.sqrt(np.mean((picks[1]-picks[0])**2))
    row['mesh_peak_rms_difference_fine_ms']=1000*np.sqrt(np.mean((picks[2]-picks[1])**2))
    csv_rows(output/'wave.csv',[row])
