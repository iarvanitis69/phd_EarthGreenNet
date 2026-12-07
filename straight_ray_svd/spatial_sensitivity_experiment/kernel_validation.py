"""Amplitude, resolution, boundary and multi-voxel validation."""
import numpy as np

from .compute_kernels import Forward, OBSERVATIONS, Picking, difference


def validate(forward, picking, kernels, selected, rays, config):
    rng = np.random.default_rng(config['seed']+313)
    result, deltas = [], []
    nominal = config['window_cycles'].index(config['nominal_window_cycles'])
    # Same perturbations for all observables and both ray approximations.
    for trial in range(config['validation_trials']):
        fraction = .0025 if trial%2 == 0 else .005
        delta = np.zeros(len(forward.voxel_reference))
        delta[selected] = rng.uniform(-fraction, fraction, len(selected))
        measure, flags = picking.measure_with_flags(forward.simulate(delta))
        actual = measure[nominal]-picking.baseline[nominal]
        physical_delta = delta*forward.voxel_reference
        deltas.append(physical_delta)
        predicted = kernels[nominal][:,selected] @ physical_delta[selected]
        for j, method in enumerate(OBSERVATIONS):
            result.append(dict(trial=trial, max_relative_perturbation=fraction, observable=method,
                               actual_s=actual[j], wave_kernel_s=predicted[j],
                               straight_s=rays['straight']@physical_delta, eikonal_s=rays['eikonal']@physical_delta,
                               switched=bool(flags[nominal,j-1]) if j in (1,2) else False))
    return result, deltas


def controls(propagate, config, forward, picking, raw, selected, distance, straight):
    # Test the strongest crossed voxel, an adjacent one and an off-ray voxel.
    near = selected[(distance[selected] > 0) & (distance[selected] < .35)]
    far = selected[distance[selected] > .7]
    n = config['window_cycles'].index(config['nominal_window_cycles'])
    idx = np.array([straight.argmax(), near[np.argmax(abs(raw[n,0,near]))],
                    far[np.argmax(abs(raw[n,0,far]))]], dtype=int)
    rows = []
    scenarios = [('nominal', forward, picking)]
    for label, kwargs in (
            ('refined', dict(dx=forward.dx/2, dt=forward.dt/2, padding=forward.padding)),
            ('extended', dict(padding=forward.padding+.8))):
        simulation = Forward(propagate, config, 'homogeneous', 5, forward.source, forward.grid, **kwargs)
        picks = Picking(simulation.simulate(), simulation.dt, simulation.frequency, config['window_cycles'])
        scenarios.append((label, simulation, picks))
    for name, simulation, picks in scenarios:
        for voxel in idx:
            levels = (.005,.01,.02,.05) if name=='nominal' else (.01,)
            for level in levels:
                derivative, _, _, plus, minus = difference(simulation,picks,voxel,level)
                for j, method in enumerate(OBSERVATIONS):
                    nominal = raw[n,j,voxel]
                    rows.append(dict(check=name, voxel=int(voxel), distance_km=distance[voxel],
                                     perturbation_percent=100*level, observable=method,
                                     kernel_km=derivative[n,j], nominal_kernel_km=nominal,
                                     absolute_difference_km=abs(derivative[n,j]-nominal),
                                     switched=bool(plus[n,j-1] or minus[n,j-1]) if j in (1,2) else False))
        if simulation is not forward:
            forward.count += simulation.count
            forward.seconds += simulation.seconds
    return rows
