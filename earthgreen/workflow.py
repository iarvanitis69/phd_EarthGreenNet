"""Run exploration, Optuna selection, final fitting and independent testing."""
import argparse
import csv
import json
import os
import random
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import optuna
import torch

from .__main__ import resolve_device
from .data import load_event_splits, load_rays, station_pairs, write_frequency_selection
from .model import EarthGreenNet
from .profiles import velocity_slowness
from .tune import evaluate, train_epoch


def log(stage, **fields):
    print(json.dumps(dict(stage=stage, **fields), allow_nan=False), flush=True)


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def seed_run(seed):
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)


def prepare_observations(rays, event_ids, device):
    events = defaultdict(list)
    selected = set(event_ids)
    for ray in rays:
        if ray.event in selected:
            events[ray.event].append(ray)
    groups, tensors = {}, {}
    for name in sorted(selected):
        pairs = list(station_pairs(events[name]))
        if not pairs:
            raise ValueError(f'{name}: no approved paired frequencies for the stored split')
        groups[name] = [(a, b, torch.as_tensor(i, device=device), torch.as_tensor(j, device=device))
                        for a, b, i, j in pairs]
        for a, b, _, _ in pairs:
            for ray in (a, b):
                if id(ray) not in tensors:
                    tensors[id(ray)] = tuple(torch.from_numpy(array).to(device) for array in
                                             (ray.indices, ray.lengths, ray.frequencies, ray.phase))
    return groups, tensors


def save_state(path, model, ids, xyz, *, include_grid=False):
    with torch.no_grad():
        slowness = model.slowness().cpu().numpy()
        a = model.a.detach().cpu().numpy()
    state = dict(voxel_id=ids, xyz_km=xyz, a=a, slowness_s_per_km=slowness,
                 velocity_km_per_s=1 / slowness)
    if include_grid:
        ijk = np.asarray([tuple(map(int, voxel.split(','))) for voxel in ids])
        if (ijk < 0).any():
            raise ValueError('Direct voxel grid indexing requires nonnegative voxel IDs')
        a_grid = np.full(tuple(ijk.max(axis=0) + 1), np.nan, dtype=a.dtype)
        a_grid[tuple(ijk.T)] = a
        state['a_grid'] = a_grid
    np.savez(path, **state)


def save_curves(path, history):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 1, sharex=True, figsize=(8, 7), constrained_layout=True)
    epochs = [row['epoch'] for row in history]
    for key in ('cross', 'total', 'validation_cross'):
        if key in history[0]:
            axes[0].plot(epochs, [row[key] for row in history], label=key)
    for key in ('spatial', 'prior', 'validation_spatial', 'validation_prior'):
        if key in history[0]:
            axes[1].plot(epochs, [row[key] for row in history], label=key)
    axes[0].set_ylabel('Data and training objective')
    axes[1].set_ylabel('Unweighted regularizers')
    axes[1].set_xlabel('Epoch')
    for ax in axes:
        ax.legend()
        ax.grid(alpha=.2)
    fig.savefig(path, dpi=150)
    plt.close(fig)


@torch.no_grad()
def validate_epoch(model, events, tensors, prior_indices):
    model.eval()
    cross = evaluate(model, events, tensors)['cross_mean']
    spatial, prior = model.regularization(prior_indices=prior_indices)
    return dict(validation_cross=cross, validation_spatial=float(spatial),
                validation_prior=float(prior))


def fit(stage, folder, train, tensors, profiles, grid, settings, device, epochs, weights,
        *, validation=None, trial=None):
    """Start a fresh model and save the best post-update validation checkpoint."""
    seed_run(settings['seed'])
    ids, xyz, edges = grid
    # Voxels seen only in held-out data stay at the reference and do not affect fitting.
    represented = np.zeros(len(ids), dtype=bool)
    for pairs in train.values():
        for a, b, _, _ in pairs:
            represented[a.indices] = True
            represented[b.indices] = True
    fit_edges = edges[represented[edges].all(axis=1)]
    prior_indices = torch.as_tensor(np.flatnonzero(represented), device=device)
    model = EarthGreenNet(*profiles, fit_edges, reference_centered=True).to(device)
    optimizer = torch.optim.Adam(model.parameters(), **settings['adam'])
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, **settings['scheduler'])
    lambda1, lambda2 = weights
    folder.mkdir()
    save_state(folder / 'initial_state.npz', model, ids, xyz)
    log(stage, status='started', epochs=epochs, lambda1=lambda1, lambda2=lambda2,
        events=len(train), output=str(folder))
    history = []
    best_cross, best_epoch = float('inf'), None
    checkpoint = dict(voxel_ids=ids, coordinates_km=xyz, seed=settings['seed'],
                      lambda1=lambda1, lambda2=lambda2, training_events=list(train),
                      validation_events=list(validation) if validation is not None else [],
                      prior_indices=prior_indices.cpu())

    with (folder / 'history.jsonl').open('w', encoding='utf-8') as stream:
        for epoch in range(1, epochs + 1):
            model.train()
            lr = optimizer.param_groups[0]['lr']
            record = train_epoch(model, optimizer, train, tensors, lambda1, lambda2,
                                 prior_indices=prior_indices)
            record.update(epoch=epoch, lr=lr)
            scheduler.step()
            log(stage, **record)
            if validation is not None:
                diagnostics = validate_epoch(model, validation, tensors, prior_indices)
                record.update(diagnostics)
                score = diagnostics['validation_cross']
                log('validation', fit=stage, trial=trial.number, epoch=epoch, **diagnostics)
                trial.report(score, epoch)
                if score < best_cross:
                    best_cross, best_epoch = score, epoch
                    torch.save(dict(checkpoint, model=model.state_dict(), epoch=epoch,
                                    validation_cross=score), folder / 'best_checkpoint.pt')
                    save_state(folder / 'best_state.npz', model, ids, xyz)
            stream.write(json.dumps(record, allow_nan=False) + '\n')
            stream.flush()
            history.append(record)
    torch.save(dict(checkpoint, model=model.state_dict(), epoch=epochs,
                    optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict()),
               folder / 'checkpoint.pt')
    save_state(folder / 'final_state.npz', model, ids, xyz, include_grid=stage == 'final_training')
    save_curves(folder / 'loss_curves.png', history)
    selection = {}
    if validation is not None:
        selection.update(best_epoch=best_epoch, best_validation_cross=best_cross)
    log(stage, status='complete', epochs=epochs, **selection)
    return model, history, best_epoch, best_cross


def exploration_ranges(history, settings):
    """Center each log range on median(cross / regularizer) where both are positive."""
    result = {}
    factors = np.asarray(settings['range_factors'])
    for coefficient, term in (('lambda1', 'spatial'), ('lambda2', 'prior')):
        ratios = np.asarray([row['cross'] / row[term] for row in history
                             if row['cross'] > 0 and row[term] > 0])
        ratios = ratios[np.isfinite(ratios)]
        bounds = np.median(ratios) * factors if ratios.size else None
        if bounds is None or not np.isfinite(bounds).all() or not 0 < bounds[0] < bounds[1]:
            result[coefficient] = dict(bounds=settings['fallback_ranges'][coefficient],
                                       source='configured_fallback')
        else:
            result[coefficient] = dict(bounds=bounds.tolist(), source='exploration')
    return result


def select_hyperparameters(output, train, valid, tensors, profiles, grid, settings, device, ranges):
    tuning = settings['optuna']
    seed = settings['seed']
    log('optuna_selection', status='started', **ranges)
    study = optuna.create_study(direction='minimize', study_name='earthgreen_workflow',
                                storage='sqlite:///' + (output / 'study.sqlite3').as_posix(),
                                sampler=optuna.samplers.TPESampler(seed=seed, **tuning['sampler']))

    def objective(trial):
        baseline = trial.user_attrs.get('baseline', False)
        weights = tuple(0. if baseline else trial.suggest_float(key, *ranges[key]['bounds'], log=True)
                        for key in ('lambda1', 'lambda2'))
        trial.set_user_attr('weights', dict(zip(('lambda1', 'lambda2'), weights)))
        stage = 'optuna_baseline' if baseline else f'optuna_trial_{trial.number}'
        _, _, epoch, score = fit(stage, output / f'trial_{trial.number:03d}', train, tensors,
                                 profiles, grid, settings, device, tuning['epochs'], weights,
                                 validation=valid, trial=trial)
        trial.set_user_attr('best_epoch', epoch)
        return score

    study.enqueue_trial({}, user_attrs={'baseline': True})
    try:
        study.optimize(objective, n_trials=tuning['trials'] + 1, n_jobs=1)
    finally:
        with (output / 'trials.csv').open('w', newline='', encoding='utf-8') as stream:
            writer = csv.writer(stream)
            writer.writerow(['trial', 'state', 'baseline', 'lambda1', 'lambda2',
                             'best_epoch', 'best_validation_cross'])
            for trial in study.trials:
                weights = trial.user_attrs.get('weights', {})
                writer.writerow([trial.number, trial.state.name, trial.user_attrs.get('baseline', False),
                                 weights.get('lambda1'), weights.get('lambda2'),
                                 trial.user_attrs.get('best_epoch'), trial.value])

    return study.best_trial


STAGES = ('exploration', 'optuna', 'final', 'test')


def run(input_file, output, settings, velocity_config, *, stage='all'):
    if stage != 'all' and stage not in STAGES:
        raise ValueError(f'Unknown stage: {stage}')
    selected = STAGES if stage == 'all' else (stage,)
    seed = settings['seed']
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError('seed must be an integer in [0, 2**32)')
    exploration = settings['exploration']
    tuning = settings['optuna']
    counts = (tuning['trials'], tuning['epochs'], exploration['epochs'])
    if any(type(count) is not int or count < 1 for count in counts):
        raise ValueError('Optuna trials and all epoch counts must be positive integers')
    if not np.isfinite(settings['adam']['lr']) or settings['adam']['lr'] <= 0:
        raise ValueError('adam.lr must be finite and positive')
    step_size = settings['scheduler']['step_size']
    gamma = settings['scheduler']['gamma']
    if type(step_size) is not int or step_size < 1 or not np.isfinite(gamma) or not 0 < gamma <= 1:
        raise ValueError('StepLR requires a positive integer step_size and 0 < gamma <= 1')
    if not 0 < exploration['fraction'] <= 1:
        raise ValueError('exploration.fraction must be in (0, 1]')
    for bounds in (exploration['range_factors'], *exploration['fallback_ranges'].values()):
        if len(bounds) != 2 or not np.isfinite(bounds).all() or not 0 < bounds[0] < bounds[1]:
            raise ValueError('Search range bounds and factors require 0 < lower < upper')
    seed_run(seed)
    device = resolve_device(settings['device'])
    log('dataset_split', status='loading', input=str(input_file), seed=seed, device=str(device))
    splits = load_event_splits(input_file)
    size = max(1, round(len(splits['training']) * exploration['fraction']))
    exploratory_ids = sorted(np.random.default_rng(seed).choice(
        splits['training'], size, replace=False).tolist())
    final_ids = splits['training'] + splits['validation']
    manifest = dict(seed=seed, input_file=str(input_file), **splits,
                    exploration=exploratory_ids, final_training=final_ids,
                    velocity_config=str(velocity_config), device=str(device))
    if 'exploration' not in selected:
        saved = json.loads((output / 'datasets.json').read_text(encoding='utf-8'))
        if any(saved.get(key) != value for key, value in manifest.items()):
            raise ValueError('Input archive, event splits, seed, velocity config or device differs from the saved run')
        saved_settings = json.loads((output / 'configuration.json').read_text(encoding='utf-8'))
        if saved_settings != settings:
            raise ValueError('Training configuration differs from the saved run')
        required, existing = {
            'optuna': ('search_ranges.json', 'study.sqlite3'),
            'final': ('best.json', 'final'),
            'test': ('final/final_state.npz', 'test.json'),
        }[stage]
        if not (output / required).is_file():
            raise ValueError(f'Stage {stage} requires {output / required}')
        if (output / existing).exists():
            raise ValueError(f'Stage {stage} already has output at {output / existing}')

    log('dataset_split', status='complete', **{name: len(events) for name, events in splits.items()},
        exploration=len(exploratory_ids), final_training=len(final_ids))

    if stage != 'test':
        fit_ids = exploratory_ids if stage == 'exploration' else final_ids
        rays, ids, xyz, edges = load_rays(input_file, event_ids=fit_ids)
        profiles, velocity_metadata = velocity_slowness(velocity_config, xyz[:, 2])
        grid = ids, xyz, edges
        groups, tensors = prepare_observations(rays, fit_ids, device)
        if 'exploration' in selected:
            output.mkdir(parents=True, exist_ok=False)
            write_json(output / 'configuration.json', settings)
            write_json(output / 'datasets.json', dict(manifest, velocity_model=velocity_metadata))
        elif saved.get('velocity_model') != velocity_metadata:
            raise ValueError('Velocity model differs from the saved run')
        frequency_file = 'exploration_frequencies.json' if stage == 'exploration' else 'fit_frequencies.json'
        write_frequency_selection(rays, output / frequency_file)

    if 'exploration' in selected:
        _, history, _, _ = fit('exploration', output / 'exploration',
                               {name: groups[name] for name in exploratory_ids}, tensors,
                               profiles, grid, settings, device, exploration['epochs'], (0., 0.))
        write_json(output / 'search_ranges.json', exploration_ranges(history, exploration))

    if 'optuna' in selected:
        ranges = json.loads((output / 'search_ranges.json').read_text(encoding='utf-8'))
        train = {name: groups[name] for name in splits['training']}
        valid = {name: groups[name] for name in splits['validation']}
        best = select_hyperparameters(output, train, valid, tensors, profiles, grid,
                                      settings, device, ranges)
        summary = dict(seed=seed, best_trial=best.number, best_epoch=best.user_attrs['best_epoch'],
                       best_validation_cross=best.value, **best.user_attrs['weights'])
        write_json(output / 'best.json', summary)
        log('optuna_selection', status='complete', **summary)

    if 'final' in selected:
        best = json.loads((output / 'best.json').read_text(encoding='utf-8'))
        fit('final_training', output / 'final', {name: groups[name] for name in final_ids},
            tensors, profiles, grid, settings, device, best['best_epoch'],
            (best['lambda1'], best['lambda2']))

    if 'test' in selected:
        expected_velocity = saved['velocity_model'] if stage == 'test' else velocity_metadata
        evaluate_test(input_file, output, splits['test'], velocity_config, expected_velocity, device)


def evaluate_test(input_file, output, event_ids, velocity_config, expected_velocity, device):
    log('test', status='started', events=len(event_ids))
    with np.load(output / 'final/final_state.npz') as state:
        ids, xyz, fitted_a = state['voxel_id'], state['xyz_km'], state['a']
    test_rays, test_ids, test_xyz, test_edges = load_rays(input_file, event_ids=event_ids)
    test_groups, test_tensors = prepare_observations(test_rays, event_ids, device)
    test_profiles, velocity_metadata = velocity_slowness(velocity_config, test_xyz[:, 2])
    if velocity_metadata != expected_velocity:
        raise ValueError('Velocity model differs from the saved run')
    fit_indices = {key: i for i, key in enumerate(ids)}
    test_shared = [(i, fit_indices[key]) for i, key in enumerate(test_ids) if key in fit_indices]
    if test_shared:
        target, source = map(list, zip(*test_shared))
        np.testing.assert_allclose(test_xyz[target], xyz[source], rtol=0, atol=1e-5)
        fitted_profiles, _ = velocity_slowness(velocity_config, xyz[source, 2])
        for test_profile, fitted_profile in zip(test_profiles, fitted_profiles):
            test_profile[target] = fitted_profile
    test_model = EarthGreenNet(*test_profiles, test_edges, reference_centered=True).to(device)
    if test_shared:
        with torch.no_grad():
            test_model.a[target] = torch.as_tensor(fitted_a[source], device=device)
    test_model.eval()
    test = evaluate(test_model, test_groups, test_tensors)
    write_frequency_selection(test_rays, output / 'test_frequencies.json')
    save_state(output / 'test_state.npz', test_model, test_ids, test_xyz)
    write_json(output / 'test.json', dict(event_ids=event_ids, **test))
    log('test', status='complete', **test)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('file', type=Path, help='Preprocessing create_input_tensor_files.hd5')
    parser.add_argument('--config', type=Path, default=Path('configuration.json'))
    parser.add_argument('--output', type=Path,
                        help='Existing run directory for continuation, or override for a new run')
    parser.add_argument('--stage', choices=('all', *STAGES), default='all',
                        help='Run one stage or the full workflow (default: all)')
    args = parser.parse_args()
    input_file = args.file.resolve()
    config_file = args.config.absolute()
    if args.output is None:
        if args.stage not in ('all', 'exploration'):
            parser.error(f'--stage {args.stage} requires --output pointing to an existing run')
        timestamp = datetime.now(timezone.utc).strftime('%Y-%m-%d_%H-%M-%S_%fZ')
        output = input_file.parent / 'outputs' / config_file.stem / timestamp
    else:
        output = args.output.resolve()
    try:
        settings = json.loads(config_file.read_text(encoding='utf-8'))
        velocity_config = settings['velocity_config']
        velocity_config = ((config_file.resolve().parent / velocity_config) if velocity_config
                           else input_file.parent / 'config.yaml')
        log('run', stage_selection=args.stage, configuration=str(config_file), output=str(output))
        run(input_file, output, settings, velocity_config, stage=args.stage)
    except (ValueError, KeyError, OSError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
