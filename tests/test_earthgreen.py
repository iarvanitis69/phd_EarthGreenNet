import math
import unittest
import tempfile
from unittest.mock import patch
from pathlib import Path

import h5py

import numpy as np
import torch

from earthgreen.data import Ray, load_rays, station_pairs
from earthgreen.model import EarthGreenNet, cross_loss
from earthgreen.profiles import velocity_slowness
from earthgreen.__main__ import resolve_device


class DeviceTests(unittest.TestCase):
    def test_device_selection(self):
        self.assertEqual(resolve_device('cpu'), torch.device('cpu'))
        with patch('torch.cuda.is_available', return_value=False):
            self.assertEqual(resolve_device('auto'), torch.device('cpu'))
            with self.assertRaisesRegex(ValueError, 'unavailable'):
                resolve_device('cuda')
        with patch('torch.cuda.is_available', return_value=True), \
                patch('torch.cuda.device_count', return_value=2):
            self.assertEqual(resolve_device('auto'), torch.device('cuda'))
            self.assertEqual(resolve_device('gpu'), torch.device('cuda'))
            self.assertEqual(resolve_device('cuda:1'), torch.device('cuda:1'))
            with self.assertRaisesRegex(ValueError, 'unavailable'):
                resolve_device('cuda:2')
        for value in ('mps', 'bad-device', 'cpu:1', None):
            with self.subTest(value=value), self.assertRaises(ValueError):
                resolve_device(value)

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA unavailable')
    def test_cuda_training_step(self):
        cpu = EarthGreenNet([.1, .1], [.4, .4], [.2, .25], [[0, 1], [1, 0]])
        gpu = EarthGreenNet([.1, .1], [.4, .4], [.2, .25], [[0, 1], [1, 0]]).to('cuda')
        for model in (cpu, gpu):
            device = model.a.device
            optimizer = torch.optim.Adam(model.parameters(), lr=.01)
            kernel = model(torch.tensor([0, 1], device=device),
                           torch.tensor([2., 3.], dtype=torch.float64, device=device),
                           torch.tensor([1., 2.], dtype=torch.float64, device=device))
            spatial, prior = model.regularization()
            loss = cross_loss(torch.ones_like(kernel), torch.ones_like(kernel),
                              kernel, torch.ones_like(kernel)) + .01 * spatial + .001 * prior
            loss.backward()
            self.assertTrue(torch.isfinite(model.a.grad).all())
            optimizer.step()
        torch.testing.assert_close(cpu.slowness(), gpu.slowness().cpu())


class PhysicsTests(unittest.TestCase):
    def test_velocity_to_slowness_and_local_z_to_depth(self):
        import yaml
        config = dict(velocity_model='example',
                      example=dict(depth_bin_edges_km=[0., 3., 26.], Vp=[4., 6.]),
                      STUDY_AREA=dict(corners=dict(
                          bottom_SW=dict(local=[0, 0, 0], geo=[0, 0, 24]),
                          top_SW=dict(local=[0, 0, 25], geo=[0, 0, -1]))))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'config.yaml'
            path.write_text(yaml.safe_dump(config))
            (lower, upper, reference), metadata = velocity_slowness(path, [22.5, 21., 2.5])
            np.testing.assert_allclose(reference, [1/4, 1/6, 1/6])
            np.testing.assert_allclose(lower, .8 * reference)
            np.testing.assert_allclose(upper, 1.2 * reference)
            self.assertEqual(metadata['name'], 'example')
            with self.assertRaisesRegex(ValueError, 'outside the study area'):
                velocity_slowness(path, [26.])

    def test_hdf5_native_reader_and_missing_phase(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'input.hd5'
            with h5py.File(path, 'w') as f:
                included = f.create_group('collections/create_input_tensor_files/events/included/e')
                for station, ids, xyz, lengths in [
                    ('A', ['0,0,0', '1,0,0'], [[0, 0, 0], [5, 0, 0]], [1., 2.]),
                    ('B', ['1,0,0', '0,0,0'], [[5, 0, 0], [0, 0, 0]], [3., 4.]),
                    ('C', [], [], [])]:
                    included.create_dataset(station + '.json', data=[0])
                    g = f.create_group(f'files/run/e/{station}/{station}_FNN.npz')
                    g.attrs.update(status='complete', phase_available=station != 'C')
                    if station == 'C':
                        continue
                    g.attrs.update(coordinate_frame='study_area_cartesian', coordinate_units='km',
                                   Lk_units='km', frequency_units='Hz',
                                   fft_phase_rule='common_utc_reference_rfft_v2',
                                   time_reference_ns=1, phase_component='HHL')
                    g.create_dataset('voxel_id', data=ids, dtype=h5py.string_dtype())
                    for key, value in dict(tensor=xyz, Lk=lengths, freqs=[0., 1., 2.],
                                           D_phase=np.ones(3, complex),
                                           phase_defined_mask=[True, True, False],
                                           fnn_frequency_mask=[False, True, True]).items():
                        g.create_dataset(key, data=value)
                pair = f.create_group('files/run/e/station_pairs/A__B_FNN_phase.npz')
                pair.attrs.update(station_1='A', station_2='B', time_reference_ns=1)
                for key, value in dict(common_freqs=[0., 1., 2.], valid_frequency_mask=[False, True, False], freqs=[1.]).items():
                    pair.create_dataset(key, data=value)
            with self.assertWarnsRegex(UserWarning, 'Skipped 1 rays'):
                rays, ids, xyz, edges = load_rays(path)
            self.assertEqual(ids, ['0,0,0', '1,0,0'])
            np.testing.assert_array_equal(rays[1].indices, [1, 0])
            np.testing.assert_array_equal(edges, [[0, 1], [1, 0]])
            pair = list(station_pairs(rays))[0]
            np.testing.assert_array_equal(pair[2], [1])

    def test_bounds_fixed_operators_and_gradient(self):
        model = EarthGreenNet([.1, .1], [.4, .4], [.2, .25], [[0, 1], [1, 0]])
        self.assertEqual(list(dict(model.named_parameters())), ['a'])
        f = torch.tensor([1., 2.], dtype=torch.float64)
        g = model(torch.tensor([0, 1]), torch.tensor([2., 3.]), f)
        expected = torch.exp(-2j * math.pi * f * (2 * .2 + 3 * .25))
        torch.testing.assert_close(g, expected)
        spatial, prior = model.regularization()
        self.assertAlmostEqual(spatial.item(), .05 ** 2)
        self.assertAlmostEqual(prior.item(), 0.)
        loss = cross_loss(torch.ones_like(g), torch.ones_like(g), g, torch.ones_like(g))
        loss.backward()
        self.assertTrue(torch.isfinite(model.a.grad).all())
        self.assertTrue((model.a.grad.abs() > 0).any())
        with torch.no_grad():
            model.a[:] = torch.tensor([-100., 100.])
        self.assertTrue((model.slowness() >= model.s_min).all())
        self.assertTrue((model.slowness() <= model.s_max).all())

    def test_source_cancellation(self):
        g1 = torch.exp(-2j * torch.tensor([.3, .7], dtype=torch.float64))
        g2 = torch.exp(-2j * torch.tensor([.5, .9], dtype=torch.float64))
        source = torch.exp(1j * torch.tensor([.2, .8], dtype=torch.float64))
        self.assertLess(cross_loss(source * g1, source * g2, g1, g2).item(), 1e-28)

    def test_pair_alignment_masks_and_event_reference(self):
        def ray(station, freqs, mask, reference=1):
            return Ray('event', station, np.array([0]), np.array([1.]), np.array(freqs),
                       np.ones(len(freqs), complex), np.array(mask), reference, 'HHL')
        r1 = ray('A', [1., 2., 3.], [True, False, True])
        r2 = ray('B', [1., 3., 4.], [False, True, True])
        pairs = list(station_pairs([r1, r2]))
        np.testing.assert_array_equal(pairs[0][2], [2])
        np.testing.assert_array_equal(pairs[0][3], [1])
        with self.assertRaises(ValueError):
            list(station_pairs([r1, ray('B', [1.], [True], reference=2)]))

    def test_synthetic_recovery(self):
        model = EarthGreenNet([.1], [.4], [.2], [])
        f = torch.tensor([.25, .5, 1.], dtype=torch.float64)
        target_s = .27
        d1 = torch.exp(-2j * math.pi * f * target_s)
        d2 = torch.exp(-2j * math.pi * f * 2 * target_s)
        optimizer = torch.optim.Adam(model.parameters(), lr=.05)
        for _ in range(200):
            optimizer.zero_grad()
            g1 = model(torch.tensor([0]), torch.tensor([1.]), f)
            g2 = model(torch.tensor([0]), torch.tensor([2.]), f)
            loss = cross_loss(d1, d2, g1, g2)
            loss.backward()
            optimizer.step()
        self.assertAlmostEqual(model.slowness().item(), target_s, places=4)


if __name__ == '__main__':
    unittest.main()
