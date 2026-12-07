"""Finite-difference acoustic simulation and waveform diagnostics."""
import ctypes
from pathlib import Path
import subprocess

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.signal import find_peaks, hilbert


DIAGNOSTICS = ('P', 'amplitude_peak', 'envelope_peak', 'energy_centroid',
               'energy_std', 'distinct_peaks', 'energy_duration_90')
DX_KM = .02
SIZE = 321
DT = .0015
DURATION = 3.2
V0 = 4.5
SOURCES = np.array([[2.0, 2.1], [3.2, 4.1], [4.1, 2.7]])
STATIONS = np.array([[1.2, 1.4], [1.2, 3.2], [1.4, 5.2], [3.0, 5.2],
                     [5.2, 5.1], [5.2, 3.1], [5.1, 1.3], [3.3, 1.2]])
SNAPSHOT_TIMES = (.45, .8, 1.15, 1.5, 1.85, 2.2)


def compile_solver(directory):
    source = Path(__file__).with_name('acoustic.cpp')
    library = Path(directory)/'acoustic.so'
    subprocess.run(['c++', '-O3', '-march=native', '-ffp-contract=off', '-DNDEBUG', '-std=c++17', '-shared', '-fPIC',
                    str(source), '-o', str(library)], check=True)
    lib = ctypes.CDLL(str(library))
    floats = np.ctypeslib.ndpointer(np.float32, flags='C_CONTIGUOUS')
    ints = np.ctypeslib.ndpointer(np.int32, flags='C_CONTIGUOUS')
    i = ctypes.c_int
    lib.propagate.argtypes = [i, i, i, floats, floats, floats, i, i, floats, ints, floats, i, ints, floats]
    lib.propagate.restype = None
    return lib.propagate


def random_slowness(percent, length_m, seed):
    if not percent:
        return np.full((SIZE, SIZE), 1/V0)
    # Gaussian covariance exp(-r^2/(2L^2)) before normalization.
    pixels = length_m/1000/DX_KM
    padding = int(np.ceil(4*pixels/np.sqrt(2)))
    noise = np.random.default_rng(seed).standard_normal((SIZE+2*padding,)*2)
    field = gaussian_filter(noise, pixels/np.sqrt(2), mode='constant')
    field = field[padding:padding+SIZE, padding:padding+SIZE].copy()
    field -= field.mean()
    field /= abs(field).max()
    return (1 + percent/100*field)/V0


class Acoustic:
    def __init__(self, propagate, slowness, frequency, dx=DX_KM, dt=DT, stations=STATIONS,
                 sponge_km=.8, padding_nodes=0):
        self.padding_nodes = padding_nodes
        self.offset = padding_nodes*dx
        if padding_nodes:
            slowness = np.pad(slowness, padding_nodes, mode='edge')
        speed = 1/slowness
        self.n = len(speed)
        self.dx, self.dt = dx, dt
        if speed.shape != (self.n, self.n) or np.any(~np.isfinite(speed)) or np.any(speed <= 0):
            raise ValueError('invalid acoustic speed grid')
        self.cfl = float(speed.max()*dt/dx)
        self.points_per_wavelength = float(speed.min()/(2*frequency*dx))
        if self.cfl >= np.sqrt(3/8) or self.points_per_wavelength < 8:
            raise ValueError('CFL or spatial sampling criterion violated')
        self.propagate = propagate
        self.courant = np.ascontiguousarray((speed*dt/dx)**2, dtype=np.float32)
        d = np.minimum(np.arange(self.n), np.arange(self.n)[::-1])*dx
        edge = np.minimum(d[:, None], d[None, :])
        self.sponge = np.ascontiguousarray(np.exp(-90*dt*np.maximum(0, 1-edge/sponge_km)**3),
                                           dtype=np.float32)
        duration = DURATION if frequency <= 2 else max(2.4, 1.65 + 2.5/frequency)
        self.time = dt*np.arange(1, round(duration/dt)+1)
        # Ricker force delayed by two periods. Zero beyond two periods either side.
        t = self.time-2/frequency
        x = (np.pi*frequency*t)**2
        pulse = np.where(abs(t) <= 2/frequency, (1-2*x)*np.exp(-x), 0)
        self.pulse = np.ascontiguousarray(pulse*(dt/dx)**2, dtype=np.float32)
        stations = np.asarray(stations)+self.offset
        coords = np.rint(stations/dx).astype(np.int32)
        if not np.allclose(coords*dx, stations):
            raise ValueError('receivers must lie on grid nodes')
        self.receivers = np.ascontiguousarray(np.ravel_multi_index(coords.T, (self.n, self.n)), dtype=np.int32)

    def simulate(self, source, save_snapshots=False):
        point = (np.asarray(source)+self.offset)/self.dx
        i, j = np.floor(point).astype(int)
        if min(i, j) < 2 or max(i, j) >= self.n-3:
            raise ValueError('source stencil is outside the interior')
        x, y = point-(i,j)
        weights = np.ascontiguousarray(np.outer([1-x,x], [1-y,y]), dtype=np.float32)
        traces = np.empty((len(self.time), len(self.receivers)), dtype=np.float32)
        steps = np.rint(np.asarray(SNAPSHOT_TIMES)/self.dt).astype(np.int32)-1 if save_snapshots else np.empty(0, dtype=np.int32)
        snapshots = np.empty((len(steps),self.n,self.n), dtype=np.float32)
        self.propagate(self.n, len(self.time), len(self.receivers), self.courant, self.sponge,
                       self.pulse, i, j, weights, self.receivers, traces, len(steps), steps, snapshots)
        if not np.isfinite(traces).all() or not np.isfinite(snapshots).all():
            raise FloatingPointError('nonfinite waveform')
        if self.padding_nodes:
            p = self.padding_nodes
            snapshots = np.ascontiguousarray(snapshots[:,p:-p,p:-p])
        return traces, snapshots, self.time[steps]


def diagnose(traces, dt, frequency, normalization):
    """Common amplitude scale, a causal P threshold and a bounded energy window."""
    signal = np.asarray(traces, dtype=float)/normalization
    n = len(signal)
    # Zero padding separates the truncated record ends before the FFT Hilbert transform.
    pad = round(1/dt)
    envelope = abs(hilbert(np.pad(signal, ((pad,pad),(0,0))), axis=0))[pad:pad+n]
    result = []
    for trace, env in zip(signal.T, envelope.T):
        above = np.flatnonzero(abs(trace) >= .01)
        if not len(above):
            raise ValueError('trace below common first-arrival threshold')
        p = above[0]
        if p > 0:
            previous, following = abs(trace[p-1:p+1])
            arrival = (p+(.01-previous)/(following-previous))*dt
        else:
            arrival = dt
        stop = p+round(2.5/frequency/dt)
        if stop > n:
            raise ValueError('diagnostic window exceeds trace duration')
        window = env[p:stop]
        time = dt*np.arange(p+1, stop+1)
        energy = window**2
        total = energy.sum()
        centroid = time@energy/total
        variance = ((time-centroid)**2)@energy/total
        peaks, _ = find_peaks(window, prominence=.12*max(window),
                              distance=max(1, round(.35/frequency/dt)))
        t05, t95 = np.interp([.05,.95], np.cumsum(energy)/total, time)
        result.append((arrival, time[np.argmax(abs(trace[p:stop]))], time[window.argmax()],
                       centroid, np.sqrt(variance), len(peaks), t95-t05))
    return np.asarray(result)
