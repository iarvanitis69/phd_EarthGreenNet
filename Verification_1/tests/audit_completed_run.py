"""Independent read-only audit of all completed Verification_1 trial archives."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np
import yaml


def audit(folder: Path) -> dict:
    """Recompute losses, physical bounds and recovery directly from HDF5 arrays."""
    config = yaml.safe_load((folder / 'configuration.yaml').read_text())
    with h5py.File(folder / 'synthetic_inputs.hd5') as handle:
        truth = handle['truth/hypotheses'][:]
        exact = handle['truth/exact_arrivals_s'][:]
        receivers = handle['stations/coordinates_km'][:]
        centers = handle['grid/centers'][:]
        indices = handle['grid/indices_IJK'][:]
        shape = centers.shape[:3]
        np.testing.assert_array_equal(indices, np.moveaxis(np.indices(shape), 0, -1))
        np.testing.assert_array_equal(handle['truth/velocity_km_s'][:], np.full(shape, 5.))
        np.testing.assert_array_equal(handle['truth/slowness_s_km'][:], np.full(shape, .2))
        expected = truth[:, 3, None] + np.linalg.norm(truth[:, None, :3] - receivers[None, :, :], axis=2) / 5.
        np.testing.assert_allclose(exact, expected, rtol=0, atol=1e-12)
        observations = {level: handle[f'noise_{level:03d}_ms/observed_arrivals_s'][:] for level in config['noise_ms']}
        bounds = {level: {key: handle[f'noise_{level:03d}_ms/bounds/{key}'][:] for key in
                          ('center', 'radius', 'lower', 'upper', 'time_lower', 'time_upper')} for level in config['noise_ms']}
    summaries = [];tested_trials = 0
    for level in config['noise_ms']:
        sub = folder / f'noise_{level:03d}_ms'
        summary = json.loads((sub / 'summary.json').read_text());region = bounds[level]
        paths = sorted(sub.glob('trial_*.hd5'))
        for path in paths:
            with h5py.File(path) as handle:
                assert handle.attrs['completed']
                v = float(handle.attrs['velocity_km_s']);hypotheses = handle['hypotheses'][:]
                assert hypotheses.shape == (100, 4)
                np.testing.assert_array_equal(handle['observed_arrivals_s'][:], observations[level])
                predicted = hypotheses[:, 3, None] + np.linalg.norm(hypotheses[:, None, :3] - receivers[None, :, :], axis=2) / v
                np.testing.assert_allclose(predicted, handle['predicted_arrivals_s'][:], rtol=0, atol=1e-12)
                residual = predicted - observations[level];sse = np.sum(residual**2)
                np.testing.assert_allclose(sse, handle.attrs['loss_sse_s2'], rtol=1e-12, atol=1e-16)
                np.testing.assert_allclose(np.sqrt(sse / 1000), handle.attrs['rmse_s'], rtol=1e-12, atol=1e-16)
                for key in ('hypotheses', 'inner_proposals', 'inner_solutions'):
                    h = handle[key][:].reshape(100, -1, 4)
                    assert (np.linalg.norm(h[..., :3] - region['center'][:, None], axis=2) <= region['radius'][:, None] + 1e-8).all()
                    assert (h[..., :3] >= region['lower'][:, None] - 1e-8).all()
                    assert (h[..., :3] <= region['upper'][:, None] + 1e-8).all()
                    assert (h[..., 3] >= region['time_lower'][:, None] - 1e-8).all()
                    assert (h[..., 3] <= region['time_upper'][:, None] + 1e-8).all()
                tested_trials += 1
        with h5py.File(sub / 'result.hd5') as handle:
            h = handle['estimated_hypotheses'][:];v = float(handle.attrs['velocity_km_s'])
            np.testing.assert_array_equal(handle['velocity_km_s'][:], np.full(shape, v))
            np.testing.assert_array_equal(handle['slowness_s_km'][:], np.full(shape, 1 / v))
            np.testing.assert_allclose(np.mean(1000 * np.linalg.norm(h[:, :3] - truth[:, :3], axis=1)), summary['mean_hypocenter_error_m'], rtol=1e-12)
            np.testing.assert_allclose(1000 * np.sqrt(np.mean((h[:, 3] - truth[:, 3])**2)), summary['origin_rmse_ms'], rtol=1e-12)
        with (sub / 'best_events.csv').open() as stream:
            assert len(list(csv.DictReader(stream))) == 100
        with (sub / 'best_arrivals.csv').open() as stream:
            assert len(list(csv.DictReader(stream))) == 1000
        summaries.append(dict(noise_ms=level, completed_velocity_trials=len(paths), events=100, stations=10,
                              all_saved_sources_and_trials_within_original_bounds=True,
                              observed_noise_standard_deviation_ms=float(1000 * np.std(observations[level] - exact))))
    source = Path(config['preprocessing']) / 'voxel_info.hd5'
    saved_audit = json.loads((folder / 'input_audit.json').read_text())
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    assert digest == saved_audit['voxel_sha256']
    with (folder / 'comparison.csv').open() as stream:
        assert len(list(csv.DictReader(stream))) == 5
    result = dict(passed=True, independent_audit=True, original_preprocessing_unchanged=True,
                  grid_shape=list(shape), grid_cells=int(np.prod(shape)), trials_tested=tested_trials,
                  unknowns=401, measurements_per_noise_level=1000, noise_experiments=summaries,
                  relative_speed_error_definition='100*abs(V_est-5)/5',
                  relative_slowness_error_definition='100*abs(1/V_est-0.2)/0.2')
    (folder / 'independent_output_audit.json').write_text(json.dumps(result, indent=2))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    arguments = parser.parse_args()
    print(json.dumps(audit(arguments.run), indent=2))
