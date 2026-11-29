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


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('file', type=Path)
    p.add_argument('--config', type=Path,
                   default=Path(__file__).resolve().parents[1] / 'phd_configuration' / 'config.yaml',
                   help='Training YAML containing lambda1 (spatial) and lambda2 (prior)')
    p.add_argument('--inspect', action='store_true')
    p.add_argument('--profile', type=Path, help='JSON: z_km, s_min, s_max, s_ref arrays (s/km)')
    p.add_argument('--velocity-config', type=Path, help='Preprocessing YAML; default: config.yaml next to input')
    p.add_argument('--s-min', type=float)
    p.add_argument('--s-max', type=float)
    p.add_argument('--s-ref', type=float)
    p.add_argument('--epochs', type=int, default=100)
    p.add_argument('--lr', type=float, default=0.01)
    p.add_argument('--lambda-spatial', type=float, help='Override config lambda1')
    p.add_argument('--lambda-prior', type=float, help='Override config lambda2')
    p.add_argument('--max-events', type=int, help='Read only the first N included events for a smoke test')
    p.add_argument('--output', type=Path, default=Path('outputs/earthgreen'))
    args = p.parse_args()
    settings = yaml.safe_load(args.config.read_text())
    if args.lambda_spatial is None:
        args.lambda_spatial = float(settings['lambda1'])
    if args.lambda_prior is None:
        args.lambda_prior = float(settings['lambda2'])
    if args.epochs < 1 or not np.isfinite(args.lr) or args.lr <= 0:
        p.error('epochs and lr must be positive')
    if any(not np.isfinite(x) or x < 0 for x in (args.lambda_spatial, args.lambda_prior)):
        p.error('regularization coefficients must be finite and nonnegative')
    rays, ids, xyz, edges = load_rays(args.file, args.max_events)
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
    model = EarthGreenNet(*values, edges)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    # Immutable observations are prepared once. Double precision protects phase accuracy.
    tensors = {id(r): (torch.from_numpy(r.indices), torch.from_numpy(r.lengths),
                       torch.from_numpy(r.frequencies), torch.from_numpy(r.phase)) for r in rays}
    event_pairs = defaultdict(list)
    for pair in pairs:
        event_pairs[pair[0].event].append(pair)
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
                loss = loss + cross_loss(d1[i], d2[j], kernels[id(r1)][i], kernels[id(r2)][j])
            if not torch.isfinite(loss):
                raise RuntimeError('Nonfinite cross loss.')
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
    metadata['velocity_model'] = velocity_metadata
    torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                    voxel_ids=ids, coordinates_km=xyz, configuration=metadata), args.output / 'checkpoint.pt')
    np.savez(args.output / 'slowness.npz', voxel_id=np.asarray(ids), xyz_km=xyz,
             slowness_s_per_km=model.slowness().detach().numpy(),
             s_min=values[0], s_max=values[1], s_ref=values[2])
    (args.output / 'history.json').write_text(json.dumps(history, indent=2) + '\n')
    (args.output / 'configuration.json').write_text(json.dumps(metadata, indent=2) + '\n')


if __name__ == '__main__':
    main()
