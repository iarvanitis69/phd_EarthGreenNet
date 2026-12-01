"""Inspect data or train with explicitly supplied physical profiles."""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import yaml

from .data import load_rays, station_pairs
from .model import EarthGreenNet, cross_loss
from .profiles import velocity_slowness
from .configuration import load_training_configuration


def resolve_device(value):
    """Resolve the requested CPU/CUDA device, rejecting unavailable GPUs."""
    if value == 'gpu':
        value = 'cuda'
    if value == 'auto':
        return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    try:
        device = torch.device(value)
    except (TypeError, RuntimeError, ValueError) as exc:
        raise ValueError('device must be cpu, cuda, cuda:N, or auto') from exc
    if device.type not in ('cpu', 'cuda') or (device.type == 'cpu' and device.index is not None):
        raise ValueError('device must be cpu, cuda, cuda:N, or auto')
    if device.type == 'cuda':
        if not torch.cuda.is_available():
            raise ValueError('CUDA requested but unavailable; select cpu or auto')
        if device.index is not None and device.index >= torch.cuda.device_count():
            raise ValueError(f'CUDA device index {device.index} is unavailable')
    return device


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('file', type=Path)
    p.add_argument('--config', type=Path,
                   help='Training YAML; default: input directory/outputs/configuration.yaml')
    p.add_argument('--inspect', action='store_true')
    p.add_argument('--set', choices=['training', 'validation', 'test', 'pilot', 'all'],
                   help='Published tensor_data split; default training')
    p.add_argument('--profile', type=Path, help='JSON: z_km, s_min, s_max, s_ref arrays (s/km)')
    p.add_argument('--velocity-config', type=Path, help='Preprocessing YAML; default: config.yaml next to input')
    p.add_argument('--s-min', type=float)
    p.add_argument('--s-max', type=float)
    p.add_argument('--s-ref', type=float)
    p.add_argument('--epochs', type=int, default=100)
    p.add_argument('--lr', type=float, default=0.01)
    p.add_argument('--device', help='Override config device: cpu, cuda, cuda:N, or auto')
    p.add_argument('--lambda-spatial', type=float, help='Override config lambda1')
    p.add_argument('--lambda-prior', type=float, help='Override config lambda2')
    p.add_argument('--max-events', type=int, help='Read only the first N included events for a smoke test')
    p.add_argument('--output', type=Path,
                   help='Default: outputs/earthgreen next to the input HDF5')
    args = p.parse_args()
    args.output = args.output or args.file.resolve().parent / 'outputs' / 'earthgreen'
    try:
        if args.inspect:
            settings = {}
        else:
            args.config, settings = load_training_configuration(args.file, args.config)
    except ValueError as exc:
        p.error(str(exc))
    args.device = args.device if args.device is not None else settings.get('device', 'cpu')
    try:
        device = resolve_device(args.device)
    except ValueError as exc:
        p.error(str(exc))
    if args.lambda_spatial is None:
        args.lambda_spatial = float(settings.get('lambda1', 1.0))
    if args.lambda_prior is None:
        args.lambda_prior = float(settings.get('lambda2', 0.1))
    if args.epochs < 1 or not np.isfinite(args.lr) or args.lr <= 0:
        p.error('epochs and lr must be positive')
    if any(not np.isfinite(x) or x < 0 for x in (args.lambda_spatial, args.lambda_prior)):
        p.error('regularization coefficients must be finite and nonnegative')
    import h5py
    with h5py.File(args.file, 'r') as archive:
        compact = archive.attrs.get('format') == 'earthgreen_phase_only_inputs_v1'
    if compact:
        args.set = args.set or 'training'
        if args.inspect:
            from .compact import load_tensor_data
            dataset = load_tensor_data(args.file, set_name=args.set, max_events=args.max_events)
            selected = defaultdict(list)
            for ray in dataset.rays:
                selected[ray.event].append(ray)
            selected_pairs = [pair for group in selected.values() for pair in station_pairs(group)]
            print(json.dumps(dict(set=args.set, events=len(selected), station_pairs=len(selected_pairs),
                                  paired_frequency_samples=sum(len(p[2]) for p in selected_pairs),
                                  global_voxels=len(dataset.voxel_ids), directed_neighbor_edges=len(dataset.edges),
                                  published_sets={key: len(value) for key, value in dataset.splits.items()}), indent=2))
            return
    if compact and args.set in ('validation', 'test'):
        p.error('Validation/test sets are read-only evaluation sets; use --inspect to inspect them.')
    rays, ids, xyz, edges = load_rays(args.file, args.max_events, set_name=args.set or 'training',
                                     geometry_config=args.velocity_config)
    events = defaultdict(list)
    for ray in rays:
        events[ray.event].append(ray)
    pairs = [pair for event in events.values() for pair in station_pairs(event)]
    print(json.dumps(dict(events=len(events), rays=len(rays), voxels=len(ids),
                          directed_neighbor_edges=len(edges), station_pairs=len(pairs),
                          paired_frequency_samples=sum(len(pair[2]) for pair in pairs)), indent=2), flush=True)
    if args.inspect:
        return
    if not pairs:
        p.error('No compatible station pairs with valid common frequencies.')
    scalars = (args.s_min, args.s_max, args.s_ref)
    velocity_metadata = None
    if args.velocity_config and (args.profile or any(x is not None for x in scalars)):
        p.error('Use velocity config, profile, or scalar bounds separately.')
    if args.profile:
        if any(x is not None for x in scalars):
            p.error('Use either --profile or all three scalar slowness arguments.')
        profile = json.loads(args.profile.read_text())
        z = np.asarray(profile['z_km'], dtype=float)
        if z.ndim != 1 or len(z) < 2 or not np.isfinite(z).all() or (np.diff(z) <= 0).any():
            p.error('z_km must contain at least two finite increasing coordinates.')
        if xyz[:, 2].min() < z[0] or xyz[:, 2].max() > z[-1]:
            p.error('Profile must cover all voxel z coordinates; extrapolation is disabled.')
        values = []
        for key in ('s_min', 's_max', 's_ref'):
            v = np.asarray(profile[key], dtype=float)
            if v.shape != z.shape or not np.isfinite(v).all():
                p.error(f'{key} must match z_km and be finite.')
            values.append(np.interp(xyz[:, 2], z, v))
    elif all(x is not None for x in scalars):
        values = [np.full(len(ids), x) for x in scalars]
    elif all(x is None for x in scalars):
        args.velocity_config = args.velocity_config or args.file.parent / 'config.yaml'
        if not args.velocity_config.is_file():
            p.error('Supply a preprocessing --velocity-config, --profile, or all scalar bounds.')
        values, velocity_metadata = velocity_slowness(args.velocity_config, xyz[:, 2])
        print(json.dumps(dict(velocity_model=velocity_metadata)), flush=True)
    else:
        p.error('Supply --profile or --s-min, --s-max, --s-ref in s/km. No physical defaults are assumed.')
    print(json.dumps(dict(device=str(device))), flush=True)
    model = EarthGreenNet(*values, edges).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    # Immutable observations are prepared once. Double precision protects phase accuracy.
    tensors = {id(r): tuple(torch.from_numpy(array).to(device) for array in
                           (r.indices, r.lengths, r.frequencies, r.phase)) for r in rays}
    event_pairs = defaultdict(list)
    for pair in pairs:
        r1, r2, i, j = pair
        event_pairs[r1.event].append((r1, r2, torch.as_tensor(i, device=device),
                                     torch.as_tensor(j, device=device)))
    args.output.mkdir(parents=True, exist_ok=True)
    observation_count = sum(len(pair[2]) for pair in pairs)
    history = []
    for epoch in range(args.epochs):
        optimizer.zero_grad()
        cross_value = 0.
        # Accumulate the exact summed objective, freeing each event graph after backward.
        for group in event_pairs.values():
            loss = model.a.sum() * 0
            kernels = {}
            for r1, r2, i, j in group:
                for r in (r1, r2):
                    if id(r) not in kernels:
                        indices, lengths, freqs, _ = tensors[id(r)]
                        kernels[id(r)] = model(indices, lengths, freqs)
                d1, d2 = tensors[id(r1)][3], tensors[id(r2)][3]
                loss = loss + cross_loss(d1[i], d2[j], kernels[id(r1)][i], kernels[id(r2)][j], reduction='sum')
            if not torch.isfinite(loss):
                raise RuntimeError('Nonfinite cross loss.')
            loss = loss / observation_count
            loss.backward()
            cross_value += loss.item()
        spatial, prior = model.regularization()
        regularizer = args.lambda_spatial * spatial + args.lambda_prior * prior
        regularizer.backward()
        if not torch.isfinite(model.a.grad).all():
            raise RuntimeError('Nonfinite gradient.')
        record = dict(epoch=epoch + 1, cross=cross_value, spatial=spatial.item(),
                      prior=prior.item(), total=cross_value + regularizer.item())
        optimizer.step()
        history.append(record)
        print(json.dumps(record), flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    metadata = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    metadata['resolved_device'] = str(device)
    metadata['training_settings'] = settings
    metadata['loss_reduction'] = 'mean'
    metadata['loss_denominators'] = dict(cross=observation_count, spatial=len(edges), prior=len(ids))
    metadata['velocity_model'] = velocity_metadata
    torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                    voxel_ids=ids, coordinates_km=xyz, configuration=metadata), args.output / 'checkpoint.pt')
    np.savez(args.output / 'slowness.npz', voxel_id=np.asarray(ids), xyz_km=xyz,
             slowness_s_per_km=model.slowness().detach().cpu().numpy(),
             s_min=values[0], s_max=values[1], s_ref=values[2])
    (args.output / 'history.json').write_text(json.dumps(history, indent=2) + '\n')
    (args.output / 'configuration.yaml').write_text(yaml.safe_dump(metadata, sort_keys=False), encoding='utf-8')


if __name__ == '__main__':
    import sys
    if len(sys.argv) == 1:
        from .gui import main as gui_main
        gui_main()
    else:
        main()
