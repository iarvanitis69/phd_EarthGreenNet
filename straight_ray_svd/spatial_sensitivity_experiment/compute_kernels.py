"""Finite-volume perturbations and waveform picking for sensitivity kernels."""
import time

import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.signal import find_peaks, hilbert

from earthgreen.eikonal_data import Geometry
from ..heterogeneous_wave_experiment.wave import Acoustic, DX_KM, random_slowness
from ..straight_ray_tracing import voxel_lengths

OBSERVATIONS = ('P', 'amplitude', 'envelope', 'centroid')
S_REF = 1/4.5


def geometry(config):
    k = round(config['domain_km']/config['voxel_km'])
    cell = config['voxel_km']
    return Geometry((k, k, 1), np.zeros(3), np.array([cell, cell, 1.]), {}, {})


def node_model(config, model, dx, grid):
    size = round(config['domain_km']/dx)+1
    axis = np.arange(size)*dx
    x, y = np.meshgrid(axis, axis, indexing='ij')
    if model == 'homogeneous':
        slowness = np.full_like(x, S_REF)
    elif model == 'layered':
        slowness = np.where(y < 2.4, 1/4.15, 1/5.05)
    elif model == 'gaussian':
        slowness = S_REF*(1+.18*np.exp(-((x-2.45)**2+(y-2.05)**2)/(2*.48**2)))
    elif model == 'random':
        field = random_slowness(20, 500, config['seed'])
        shape = np.arange(len(field))*DX_KM
        offset = (shape[-1]-axis[-1])/2
        slowness = RegularGridInterpolator((shape, shape), field)((x+offset, y+offset))
    else:
        raise ValueError(f'unknown model {model}')
    # Half-open cells, with the last physical grid node belonging to the last cell.
    index = np.minimum(np.floor(np.round(axis/grid.spacing[0], 10)).astype(int), grid.shape[0]-1)
    voxel_ids = index[:, None]*grid.shape[1]+index[None, :]
    return slowness, voxel_ids


def ray_lengths(path, grid):
    lengths = np.zeros(np.prod(grid.shape))
    for a, b in zip(path[:-1], path[1:]):
        ids, segment = voxel_lengths(np.r_[a, .5], np.r_[b, .5], grid)
        np.add.at(lengths, ids, segment)
    return lengths


def envelope(trace, dt):
    pad = round(.75/dt)
    return abs(hilbert(np.pad(np.asarray(trace, dtype=float), (pad, pad))))[pad:-pad]


def quadratic_peak(values, index):
    if 0 < index < len(values)-1:
        left, middle, right = values[index-1:index+2]
        curvature = left-2*middle+right
        if curvature < 0:
            return index + np.clip(.5*(left-right)/curvature, -.5, .5)
    return float(index)


class Picking:
    """Fixed baseline threshold, windows and candidate peak branches."""
    def __init__(self, trace, dt, frequency, cycles):
        self.dt = dt
        self.frequency = frequency
        self.threshold = .01*abs(trace).max()
        _, first = self.arrival(trace, len(trace))
        self.start = max(0, first-round(.1/frequency/dt))
        self.stops = [first+round(window/frequency/dt) for window in cycles]
        if max(self.stops) > len(trace):
            raise ValueError('baseline packet window exceeds the acoustic recording')
        # Fix a cosine taper beyond the longest measurement window to suppress
        # leakage of late boundary energy into the FFT Hilbert envelope.
        samples = np.arange(len(trace))
        taper_start = max(self.stops)+round(.15/frequency/dt)
        taper_length = max(1, round(.65/frequency/dt))
        self.analytic_taper = .5*(1+np.cos(np.pi*np.clip((samples-taper_start)/taper_length,0,1)))
        self.baseline, _ = self.measure(trace)
        env = envelope(trace*self.analytic_taper, dt)
        self.branches = []
        for end in self.stops:
            candidates = []
            for series in (abs(trace), env):
                window = series[self.start:end]
                peaks = find_peaks(window, prominence=.02*window.max())[0]
                candidates.append(self.start+np.unique(np.r_[peaks, np.argmax(window)]))
            self.branches.append(candidates)

    def arrival(self, trace, stop):
        values = abs(trace[:stop])
        crossings = np.flatnonzero(values >= self.threshold)
        if not len(crossings):
            raise ValueError('no first arrival at fixed threshold')
        i = int(crossings[0])
        if i == 0:
            return self.dt, i
        fraction = (self.threshold-values[i-1])/(values[i]-values[i-1])
        return (i+fraction)*self.dt, i

    def measure(self, trace):
        trace = np.asarray(trace, dtype=float)
        amplitude = abs(trace)
        env = envelope(trace*self.analytic_taper, self.dt)
        p, _ = self.arrival(trace, min(self.stops))
        result, indices = [], []
        for end in self.stops:
            a, h = [self.start+int(np.argmax(series[self.start:end])) for series in (amplitude, env)]
            peak_a = quadratic_peak(amplitude, a) if self.start < a < end-1 else a
            peak_h = quadratic_peak(env, h) if self.start < h < end-1 else h
            weights = env[self.start:end]**2
            t = (np.arange(self.start, end)+1)*self.dt
            result.append((p, (peak_a+1)*self.dt, (peak_h+1)*self.dt, (t@weights)/weights.sum()))
            indices.append((peak_a, peak_h))
        return np.asarray(result), np.asarray(indices)

    def measure_with_flags(self, trace):
        times, indices = self.measure(trace)
        switches = np.zeros((len(self.stops), 2), dtype=bool)
        for i, branches in enumerate(self.branches):
            for j, indices_base in enumerate(branches):
                base = self.baseline[i,j+1]/self.dt-1
                shifted = indices[i,j]
                switches[i,j] = (np.argmin(abs(indices_base-base)) != np.argmin(abs(indices_base-shifted))
                                  or abs(base-shifted)*self.dt > .15/self.frequency)
        return times, switches


class Forward:
    def __init__(self, propagate, config, model, frequency, source, grid, dx=None, dt=None, padding=None):
        self.propagate = propagate
        self.dx = dx or (.05 if frequency == 2 or (model == 'homogeneous' and frequency == 5)
                         else .025 if frequency == 5 else .02)
        self.dt = dt or .0015
        self.padding = padding if padding is not None else (2.8 if frequency == 2 else 1.6)
        self.slowness, self.voxel_ids = node_model(config, model, self.dx, grid)
        ids = self.voxel_ids.ravel()
        self.voxel_reference = np.bincount(ids, weights=self.slowness.ravel())/np.bincount(ids)
        self.source = np.asarray(source)
        self.frequency = frequency
        self.station = np.asarray(config['station_km'])[None]
        self.required_samples = None
        self.count = 0
        self.seconds = 0.
        self.grid = grid
        self.pad_nodes = round(self.padding/self.dx)
        self.fixed_padding_courant = np.ascontiguousarray(
            (self.dt/self.dx/np.pad(self.slowness, self.pad_nodes, mode='edge'))**2, dtype=np.float32)

    def simulate(self, delta=None):
        start = time.perf_counter()
        medium = self.slowness if delta is None else self.slowness*(1+delta[self.voxel_ids])
        wave = Acoustic(self.propagate, medium, self.frequency, dx=self.dx, dt=self.dt,
                        stations=self.station, padding_nodes=self.pad_nodes)
        # A perturbation at the physical boundary never changes the exterior layer.
        p = self.pad_nodes
        if delta is not None and p:
            fixed = self.fixed_padding_courant
            wave.courant[:p] = fixed[:p]
            wave.courant[-p:] = fixed[-p:]
            wave.courant[p:-p,:p] = fixed[p:-p,:p]
            wave.courant[p:-p,-p:] = fixed[p:-p,-p:]
        total_samples = len(wave.time)
        if self.required_samples is not None:
            wave.time = wave.time[:self.required_samples]
            wave.pulse = wave.pulse[:self.required_samples]
        trace, _, _ = wave.simulate(self.source)
        trace = np.pad(trace[:,0], (0, total_samples-len(trace)))
        self.count += 1
        self.seconds += time.perf_counter()-start
        return trace


def difference(forward, picking, voxel, perturbation):
    delta = np.zeros(np.prod(forward.grid.shape))
    delta[voxel] = perturbation
    plus, plus_flags = picking.measure_with_flags(forward.simulate(delta))
    minus, minus_flags = picking.measure_with_flags(forward.simulate(-delta))
    return (plus-minus)/(2*perturbation*forward.voxel_reference[voxel]), plus, minus, plus_flags, minus_flags


def compute(forward, picking, selected):
    shape = (len(picking.stops), len(OBSERVATIONS), np.prod(forward.grid.shape))
    kernels, plus, minus = [np.full(shape, np.nan) for _ in range(3)]
    plus_switch = np.zeros((shape[0], 2, shape[-1]), dtype=bool)
    minus_switch = plus_switch.copy()
    for voxel in selected:
        kernels[:,:,voxel], plus[:,:,voxel], minus[:,:,voxel], plus_switch[:,:,voxel], minus_switch[:,:,voxel] = (
            difference(forward, picking, voxel, .01))
    return dict(kernels_km=kernels, picks_plus_s=plus, picks_minus_s=minus,
                plus_peak_switch=plus_switch, minus_peak_switch=minus_switch)
