"""Discrete travel times, loopless candidate paths, and Hilbert peak sensitivities."""
from itertools import product

import h5py
import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import dijkstra
from scipy.signal import hilbert, find_peaks
from earthgreen.eikonal_data import Geometry, _cart
from straight_ray_svd.straight_ray_tracing import voxel_lengths


def load_geometry(pilot, boundaries, limit):
    with h5py.File(pilot) as f:
        grid = Geometry(tuple(f['grid/shape'][:]), f['grid/origin_km'][:],
                        f['grid/spacing_km'][:], {}, {})
        reference = f['grid/reference'][:]
        profile = f.attrs['reference_profile']
        preferred = [event for split in ('training', 'validation', 'test')
                     for event in f[f'{split}/events'].asstr()[:]]
    events, sources, stations, pairs = [], [], {}, []
    high = grid.origin + grid.spacing * grid.shape
    with h5py.File(boundaries) as f:
        catalog = f['collections/boundaries/events/included']
        for event in dict.fromkeys([*preferred, *sorted(catalog)]):
            try:
                source = grid.validate_point(_cart(f, event), event)
            except ValueError:
                continue
            if np.any(source < grid.origin + 2.01) or np.any(source > high - 2.01):
                continue
            receivers = {}
            for key in sorted(catalog[event]):
                if key == 'event.json' or not key.endswith('.json'):
                    continue
                name = key[:-5]
                try:
                    receivers[name] = grid.validate_point(_cart(f, event, name), name)
                except ValueError:
                    continue
            if len(receivers) < 4:
                continue
            for name, point in receivers.items():
                coord = tuple(point)
                index = stations.setdefault((name, coord), len(stations))
                pairs.append((len(events), index))
            events.append(event)
            sources.append(source)
            if len(events) == limit:
                break
    return grid, reference, profile, events, np.asarray(sources), list(stations), np.asarray(pairs)


def anomalies(centers, ref, sources):
    center = np.median(sources, axis=0)
    def gaussian(offset, sigma):
        return np.exp(-.5 * np.sum(((centers - center - offset) / sigma)**2, axis=1))
    first = .16 * gaussian([0, 0, 2.5], [8, 8, 4])
    second = -.13 * gaussian([12, -9, -4], [6, 9, 3.5])
    return {'single': ref * (1 + first), 'multiple': ref * (1 + first + second)}


class Paths:
    def __init__(self, grid, frequency=.7, count=3):
        self.grid = grid
        self.frequency = frequency
        self.count = count
        self.xyz = grid.grid()[1]
        shape = np.array(grid.shape)
        cells = np.indices(shape).reshape(3, -1).T
        edges = []
        for delta in product((-1, 0, 1), repeat=3):
            if delta == (0, 0, 0):
                continue
            other = cells + delta
            inside = np.all((other >= 0) & (other < shape), axis=1)
            i = np.flatnonzero(inside)
            j = np.ravel_multi_index(other[inside].T, grid.shape)
            edges.append((i, j, np.full(len(i), np.linalg.norm(delta * grid.spacing))))
        self.left, self.right, self.length = np.concatenate(edges, axis=1)
        self.left, self.right = self.left.astype(int), self.right.astype(int)

    def connectors(self, points):
        q = (points - self.grid.origin) / self.grid.spacing - .5
        lows = np.floor(q).astype(int)
        links = []
        for point, low in zip(points, lows):
            cells = np.unique(np.clip(low + np.array(list(product((0, 1), repeat=3))),
                                      0, np.array(self.grid.shape) - 1), axis=0)
            ids = np.ravel_multi_index(cells.T, self.grid.shape)
            links.append([(i, *voxel_lengths(point, self.xyz[i], self.grid)) for i in ids])
        return links

    def trace(self, model, sources, stations, pairs):
        n = len(model)
        points = np.vstack((sources, stations))
        links = self.connectors(points)
        end_i, end_j, costs = [], [], []
        for root, group in enumerate(links, n):
            for i, ids, length in group:
                end_i.append(root)
                end_j.append(i)
                costs.append(max(1e-12, length @ model[ids]))
        base = .5 * self.length * (model[self.left] + model[self.right])
        graph = sparse.csr_matrix((np.r_[base, costs],
                                   (np.r_[self.left, end_i], np.r_[self.right, end_j])),
                                  shape=(n + len(points), n + len(points)))
        used = np.unique(np.r_[pairs[:, 0], len(sources) + pairs[:, 1]])
        dist, pred = dijkstra(graph, indices=n + used, return_predecessors=True)
        index = {k: i for i, k in enumerate(used)}

        def leg(row, node):
            route = []
            while node < n:
                route.append(node)
                node = pred[row, node]
            return route

        routes, lengths = [], []
        for e, s in pairs:
            s += len(sources)
            i, j = index[e], index[s]
            travel = dist[i, :n] + dist[j, :n]
            direct = int(travel.argmin())
            baseline = travel[direct]
            # Candidate paths join two discrete first-arrival characteristics.
            # Spatial separation and a maximum delay screen degenerate candidates.
            delay = min(.65 / self.frequency, .18 * baseline)
            options = np.flatnonzero(travel <= baseline + delay)
            options = options[np.argsort(travel[options], kind='stable')]
            accepted = []
            used_nodes = set()
            for node in options:
                a, b = leg(i, node), leg(j, node)
                path = tuple(a[::-1] + b[1:])
                if len(set(path)) != len(path) or path in accepted:
                    continue
                interior = set(path[1:-1])
                if accepted and len(interior - used_nodes) < max(2, round(.15 * len(path))):
                    continue
                accepted.append(path)
                used_nodes.update(interior)
                if len(accepted) == self.count:
                    break
            if not accepted:
                raise RuntimeError('No loopless in-domain route')
            current = []
            for path in accepted:
                length = {}
                for root, node in ((e, path[0]), (s, path[-1])):
                    ids, values = next((ids, values) for i0, ids, values in links[root] if i0 == node)
                    for k, v in zip(ids, values):
                        length[k] = length.get(k, 0.) + v
                for a, b in zip(path[:-1], path[1:]):
                    half = .5 * np.linalg.norm(self.xyz[a] - self.xyz[b])
                    length[a] = length.get(a, 0.) + half
                    length[b] = length.get(b, 0.) + half
                current.append(length)
            routes.append(accepted)
            lengths.append(current)
        return routes, lengths


def peak(times, frequency, amplitude=None, phase=None, origin=0., noise=0., rng=None):
    """Synthesize real traces. Differentiate the sub-sample three-point peak."""
    amplitude = np.ones(len(times)) if amplitude is None else np.asarray(amplitude)
    phase = np.zeros(len(times)) if phase is None else np.asarray(phase)
    dt = .005 / frequency
    # Fixed absolute clock relative to earliest geometric path, with edge padding.
    clock = np.arange(np.floor((min(times) - 4/frequency)/dt),
                      np.ceil((max(times) + 4/frequency)/dt)) * dt
    x = clock[None, :] - times[:, None] - origin
    sigma = .55 / frequency
    omega = 2*np.pi*frequency
    g = amplitude[:, None] * np.exp(-.5 * (x/sigma)**2)
    theta = omega*x + phase[:, None]
    wave = g*np.cos(theta)
    d_wave = g*(x/sigma**2*np.cos(theta) + omega*np.sin(theta))
    signal = wave.sum(axis=0)
    if noise:
        signal += noise*rng.standard_normal(len(signal))
    analytic = hilbert(signal)
    analytic_deriv = hilbert(d_wave, axis=-1)
    power = abs(analytic)**2
    k = int(power.argmax())
    if not 0 < k < len(clock)-1:
        raise ValueError('Hilbert maximum at the edge of the sampling window')
    y0, y1, y2 = power[k-1:k+2]
    denominator = y0 - 2*y1 + y2
    numerator = y0 - y2
    d0, d1, d2 = 2*(analytic[k-1:k+2].conj()*analytic_deriv[:, k-1:k+2]).real.T
    weights = .5*dt*((d0-d2)*denominator - numerator*(d0-2*d1+d2))/denominator**2
    maxima = find_peaks(power)[0]
    other = maxima[abs(maxima-k) > .25/frequency/dt]
    gap = 1 - (power[other].max()/y1 if len(other) else 0.)
    return clock[k] + .5*dt*numerator/denominator, weights, gap


def predict(engine, model, sources, stations, pairs, *, origin=None, amplitude=None,
            phase=None, noise=0., rng=None, paths=None):
    routes, lengths = engine.trace(model, sources, stations, pairs) if paths is None else paths
    rows, cols, values = [], [], []
    picks, gaps, times = [], [], []
    for i, (e, _) in enumerate(pairs):
        segments = lengths[i]
        tau = np.array([sum(model[k]*v for k, v in leg.items()) for leg in segments])
        m = len(tau)
        time, weights, gap = peak(tau, engine.frequency, None if amplitude is None else amplitude[i, :m],
                                  None if phase is None else phase[i, :m],
                                  0. if origin is None else origin[e], noise, rng)
        for leg, weight in zip(segments, weights):
            for k, v in leg.items():
                rows.append(i)
                cols.append(k)
                values.append(weight*v)
        picks.append(time)
        gaps.append(gap)
        times.append(tau)
    jacobian = sparse.csr_matrix((values, (rows, cols)), shape=(len(pairs), len(model)))
    return np.asarray(picks), jacobian, np.asarray(gaps), (routes, lengths), times
