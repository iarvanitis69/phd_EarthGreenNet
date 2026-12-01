"""Tune mean-loss regularization weights on a fixed, disjoint event validation split."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import optuna
import torch
import yaml

from .__main__ import resolve_device
from .data import load_rays, station_pairs, load_event_splits
from .diagnose_gradients import sha256, table
from .model import EarthGreenNet, cross_loss
from .configuration import load_training_configuration


def split_events(names, validation_fraction, seed):
    names = sorted(names)
    if len(names) < 2 or not 0 < validation_fraction < 1:
        raise ValueError('Need at least two paired events and 0 < validation_fraction < 1')
    order = np.random.default_rng(seed).permutation(len(names))
    n_valid = min(len(names) - 1, max(1, int(round(len(names) * validation_fraction))))
    valid = {names[i] for i in order[:n_valid]}
    return [name for name in names if name not in valid], [name for name in names if name in valid]


def event_cross(model, group, tensors):
    loss = model.a.sum() * 0
    kernels = model.event_kernels(group, tensors) if hasattr(model, 'event_kernels') else {}
    for r1, r2, i, j in group:
        for ray in (r1, r2):
            if id(ray) not in kernels:
                indices, lengths, frequencies, _ = tensors[id(ray)]
                kernels[id(ray)] = model(indices, lengths, frequencies)
        loss = loss + cross_loss(tensors[id(r1)][3][i], tensors[id(r2)][3][j],
                                 kernels[id(r1)][i], kernels[id(r2)][j], reduction='sum')
    return loss


@torch.no_grad()
def evaluate(model, groups, tensors):
    total = sum(float(event_cross(model, group, tensors)) for group in groups.values())
    n = sum(len(pair[2]) for group in groups.values() for pair in group)
    if not n or not np.isfinite(total):
        raise ValueError('Validation/evaluation needs finite loss and nonempty observations')
    return dict(cross_sum=total, samples=n, cross_mean=total / n)


def train_epoch(model, optimizer, groups, tensors, lambda1, lambda2, *, prior_indices=None):
    """Same globally averaged objective and event-wise accumulation as the production trainer."""
    optimizer.zero_grad()
    cross = 0.
    observation_count = sum(len(pair[2]) for group in groups.values() for pair in group)
    for group in groups.values():
        loss = event_cross(model, group, tensors) / observation_count
        if not torch.isfinite(loss):
            raise RuntimeError('Nonfinite training cross loss')
        loss.backward()
        cross += float(loss.detach())
    spatial, prior = model.regularization(prior_indices=prior_indices)
    reg = lambda1 * spatial + lambda2 * prior
    if lambda1 or lambda2:
        reg.backward()
    if not torch.isfinite(model.a.grad).all():
        raise RuntimeError('Nonfinite training gradients')
    if hasattr(model,'beta') and (model.beta.grad is None or not torch.isfinite(model.beta.grad).all()):
        raise RuntimeError('Missing or nonfinite beta gradient')
    record = dict(cross=cross, spatial=float(spatial.detach()), prior=float(prior.detach()),
                  total=cross + float(reg.detach()))
    optimizer.step()
    if hasattr(model,'project_beta'):
        model.project_beta()
        record['beta']=float(model.beta.detach())
    return record


def export_study(study, output):
    finished = [trial for trial in study.trials if trial.state == optuna.trial.TrialState.COMPLETE]
    with (output / 'trials.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['trial', 'state', 'lambda1', 'lambda2', 'validation_cross_mean'])
        for trial in study.trials:
            writer.writerow([trial.number, trial.state.name, trial.params.get('lambda1'), trial.params.get('lambda2'), trial.value])
    if not finished:
        return
    best = study.best_trial
    manifest = json.loads((output / 'study_config.json').read_text())
    initial_value = manifest['initial_validation']['cross_mean']
    summary = dict(best_trial=best.number, best_params=best.params, validation_cross_mean=best.value,
                   initial_validation_cross_mean=initial_value,
                   improvement_over_initial_percent=100 * (initial_value - best.value) / initial_value if initial_value else None,
                   completed_trials=len(finished), total_trials=len(study.trials),
                   objective='final post-update validation cross SUM / validation paired frequency samples',
                   best_trial_model=str(output / f'trial_{best.number:03d}' / 'checkpoint.pt'),
                   requires_1000epoch_confirmation=True)
    (output / 'best.json').write_text(json.dumps(summary, indent=2) + '\n')
    (output / 'best_params.yaml').write_text(yaml.safe_dump(best.params))
    rows = [[trial.number, f'{trial.params["lambda1"]:.8g}', f'{trial.params["lambda2"]:.8g}', f'{trial.value:.10g}']
            for trial in sorted(finished, key=lambda t: t.value)]
    report = ['# Optuna lambda search',
              f"Initial reference validation mean cross loss: {initial_value:.10g}. "
              f"Best completed-trial validation mean cross loss: {best.value:.10g}. "
              + ('The best trial improves on the initial reference.' if best.value < initial_value
                 else 'No completed trial improves on the initial reference; do not treat the winning coefficients as a demonstrated improvement.'),
              'Each trial starts from the same deterministic reference logits and a fresh Adam optimizer. '
              'The physics and the production MEAN reduction is used. Only the train-event cross loss contributes '
              'gradients; validation events never contribute gradients. All represented voxel geometry and physical '
              'profiles are retained, including voxels only traversed by validation rays (geometry only, no phase fitting).',
              'The ranking uses the final post-update mean validation cross loss at the fixed trial epoch budget. '
              'The weighted training total is not the optimization target. The initial reference and the two fixed '
              'coefficient pairs are controls. Full-data checkpoints must not be evaluated as held-out controls because '
              'they have already seen these validation events.',
              'Training uses global per-sample means. The selected '
              'values are candidates for '
              'confirmation with a larger epoch budget and additional splits, not universal coefficients for '
              'every dataset size.',
              table(['Trial', 'lambda1', 'lambda2', 'Final validation cross mean'], rows),
              f'Best completed trial: {best.number}. Short-budget rankings need confirmation at 1000 epochs; '
              'this is validation-based hyperparameter selection, not an independent test-set estimate. '
              'The active training YAML is not overwritten with the winner.',
              'The event split, counts, input/checkpoint/source hashes and search settings are saved in study_config.json. '
              'SQLite stores completed and intermediate trial results. Re-running the same command resumes toward the '
              'requested total trial count and rejects changed data/settings. A resumed seeded TPE sampler can produce '
              'a different sequence of future suggestions than an uninterrupted process.',
              '![Validation curves](validation_curves.png)', '![Search results](search_results.png)']
    (output / 'report.md').write_text('\n\n'.join(report) + '\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(10, 5), constrained_layout=True)
    for trial in finished:
        points = sorted(trial.intermediate_values.items())
        ax.plot([p[0] for p in points], [p[1] for p in points],
                label=f"#{trial.number}: {trial.params['lambda1']:.2g} / {trial.params['lambda2']:.2g}",
                linewidth=2.5 if trial.number == best.number else 1, alpha=1 if trial.number == best.number else .7)
    ax.set_xlabel('Epoch (after update)')
    ax.set_ylabel('Validation mean cross loss')
    ax.grid(alpha=.2)
    ax.legend(fontsize=8, ncol=2)
    fig.savefig(output / 'validation_curves.png', dpi=180)
    fig.savefig(output / 'validation_curves.pdf')
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(7, 5), constrained_layout=True)
    points = ax.scatter([t.params['lambda1'] for t in finished], [t.params['lambda2'] for t in finished],
                        c=[t.value for t in finished], cmap='viridis_r', s=90)
    for trial in finished:
        ax.annotate(str(trial.number), (trial.params['lambda1'], trial.params['lambda2']), xytext=(5, 5), textcoords='offset points')
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlabel('lambda1 (spatial, MEAN)')
    ax.set_ylabel('lambda2 (prior, MEAN)')
    fig.colorbar(points, ax=ax, label='Final validation mean cross loss (lower is better)')
    fig.savefig(output / 'search_results.png', dpi=180)
    fig.savefig(output / 'search_results.pdf')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('reference_run', type=Path, help='Existing run providing saved bounds, voxel mapping and input path')
    parser.add_argument('--config', type=Path, help='Default: input directory/outputs/configuration.yaml')
    parser.add_argument('--output', type=Path,
                        help='Default: input HDF5 directory/outputs/optuna_lambdas_TRIALSxEPOCHS')
    parser.add_argument('--trials', type=int, help='Total target trial count, including previously completed trials')
    parser.add_argument('--epochs', type=int)
    parser.add_argument('--device')
    args = parser.parse_args()
    reference = args.reference_run.resolve()
    cp_path = reference / 'checkpoint.pt'
    cp = torch.load(cp_path, map_location='cpu', weights_only=False)
    state, config = cp['model'], cp['configuration']
    try:
        args.config, settings = load_training_configuration(config['file'], args.config)
    except ValueError as exc:
        parser.error(str(exc))
    tuning = settings['optuna']
    trials = args.trials if args.trials is not None else int(tuning['trials'])
    epochs = args.epochs if args.epochs is not None else int(tuning['epochs'])
    eval_every = int(tuning['eval_every'])
    if min(trials, epochs, eval_every) < 1:
        parser.error('trials, epochs and eval_every must be positive')
    for key in ('lambda1_range', 'lambda2_range'):
        limits = tuning[key]
        if len(limits) != 2 or not np.isfinite(limits).all() or not 0 < limits[0] < limits[1]:
            parser.error(f'{key} requires finite 0 < lower < upper')
    device = resolve_device(args.device or settings.get('device', 'cpu'))
    output = (args.output or Path(config['file']).resolve().parent / 'outputs' / f'optuna_lambdas_{trials}x{epochs}').resolve()
    if output == reference or reference in output.parents:
        parser.error('Use a study output outside the reference training run')
    import h5py
    with h5py.File(config['file'], 'r') as archive:
        compact = archive.attrs.get('format') == 'earthgreen_phase_only_inputs_v1'
    published = load_event_splits(config['file']) if compact else None
    if compact and config['max_events'] is not None:
        parser.error('Use a full-geometry reference run for published-split tuning, without --max-events')
    selected_events = published['training'] + published['validation'] if compact else None
    rays, ids, xyz, edges = load_rays(Path(config['file']), config['max_events'], event_ids=selected_events,
                                     geometry_config=config.get('velocity_config'))
    np.testing.assert_array_equal(ids, cp['voxel_ids'])
    np.testing.assert_array_equal(xyz, cp['coordinates_km'])
    np.testing.assert_array_equal(edges, state['edges'].numpy())
    events, groups = defaultdict(list), {}
    for ray in rays:
        events[ray.event].append(ray)
    for name, event in events.items():
        pairs = list(station_pairs(event))
        if pairs:
            groups[name] = [(a, b, torch.as_tensor(i, device=device), torch.as_tensor(j, device=device)) for a, b, i, j in pairs]
    if published is not None:
        train_names, valid_names = published['training'], published['validation']
        if set(train_names + valid_names) != set(groups):
            parser.error('Published train/validation events have missing pairs')
    else:
        train_names, valid_names = split_events(groups, tuning['validation_fraction'], tuning['seed'])
    train = {name: groups[name] for name in train_names}
    valid = {name: groups[name] for name in valid_names}
    active = {id(ray): ray for group in groups.values() for pair in group for ray in pair[:2]}
    tensors = {id(ray): tuple(torch.from_numpy(array).to(device) for array in
                             (ray.indices, ray.lengths, ray.frequencies, ray.phase)) for ray in active.values()}
    def new_model():
        return EarthGreenNet(state['s_min'].clone(), state['s_max'].clone(), state['s_ref'].clone(), state['edges'].clone()).to(device)
    init = new_model()
    manifest = dict(split_policy='published_tensor_data' if compact else 'seeded_event_split', loss_reduction='mean', reference_run=str(reference), checkpoint_sha256=sha256(cp_path), input_sha256=sha256(config['file']),
                    source_sha256={str(p): sha256(p) for p in (Path(__file__), Path(__file__).with_name('model.py'), Path(__file__).with_name('data.py'))},
                    epochs=epochs, lr=config['lr'], device=str(device), seed=tuning['seed'], eval_every=eval_every,
                    lambda1_range=tuning['lambda1_range'], lambda2_range=tuning['lambda2_range'],
                    train_events=train_names, validation_events=valid_names,
                    train_samples=sum(len(p[2]) for group in train.values() for p in group),
                    validation_samples=sum(len(p[2]) for group in valid.values() for p in group),
                    represented_voxels=len(ids), directed_edges=len(edges),
                    initialization='production reference logit; no final checkpoint logits loaded',
                    initial_validation=evaluate(init, valid, tensors),
                    torch=torch.__version__, numpy=np.__version__, optuna=optuna.__version__)
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = output / 'study_config.json'
    if manifest_path.exists():
        if json.loads(manifest_path.read_text()) != manifest:
            parser.error('Study settings/data/source differ; use a new output folder')
    else:
        manifest_path.write_text(json.dumps(manifest, indent=2) + '\n')
        np.savez(output / 'initial_state.npz', a=init.a.detach().cpu().numpy(), voxel_id=np.asarray(ids))
    storage = 'sqlite:///' + str(output / 'study.sqlite3')
    study = optuna.create_study(study_name='earthgreen_lambdas', storage=storage,
                                sampler=optuna.samplers.TPESampler(seed=tuning['seed'], n_startup_trials=4),
                                pruner=optuna.pruners.NopPruner(), direction='minimize', load_if_exists=True)
    for fixed in ({'lambda1': .01, 'lambda2': .001}, {'lambda1': float(settings.get('lambda1', 1.0)), 'lambda2': float(settings.get('lambda2', 0.1))}):
        if all(tuning[key + '_range'][0] <= value <= tuning[key + '_range'][1] for key, value in fixed.items()):
            study.enqueue_trial(fixed, skip_if_exists=True)
    print(json.dumps(dict(train_events=len(train), validation_events=len(valid), train_samples=manifest['train_samples'],
                          validation_samples=manifest['validation_samples'], initial_validation=manifest['initial_validation'])), flush=True)
    def objective(trial):
        lambda1 = trial.suggest_float('lambda1', *tuning['lambda1_range'], log=True)
        lambda2 = trial.suggest_float('lambda2', *tuning['lambda2_range'], log=True)
        model = new_model()
        assert torch.equal(model.a, init.a)
        optimizer = torch.optim.Adam(model.parameters(), lr=config['lr'])
        folder = output / f'trial_{trial.number:03d}'
        folder.mkdir(exist_ok=False)
        trial.set_user_attr('initial_validation_cross_mean', manifest['initial_validation']['cross_mean'])
        print(json.dumps(dict(trial=trial.number, lambda1=lambda1, lambda2=lambda2, status='started')), flush=True)
        with (folder / 'history.jsonl').open('w') as history:
            for epoch in range(1, epochs + 1):
                record = train_epoch(model, optimizer, train, tensors, lambda1, lambda2)
                record['epoch'] = epoch
                if epoch % eval_every == 0 or epoch == epochs:
                    validation = evaluate(model, valid, tensors)
                    record['validation_cross_mean_after_update'] = validation['cross_mean']
                    trial.report(validation['cross_mean'], epoch)
                    print(json.dumps(dict(trial=trial.number, **record)), flush=True)
                history.write(json.dumps(record) + '\n')
                history.flush()
        final_train = evaluate(model, train, tensors)
        with torch.no_grad():
            spatial, prior = model.regularization()
        final = dict(lambda1=lambda1, lambda2=lambda2, epochs=epochs, train=final_train,
                     validation=validation, spatial=float(spatial), prior=float(prior))
        (folder / 'final.json').write_text(json.dumps(final, indent=2) + '\n')
        torch.save(dict(model=model.state_dict(), voxel_ids=ids, coordinates_km=xyz,
                        tuning_parameters=final, study_manifest=str(manifest_path)), folder / 'checkpoint.pt')
        trial.set_user_attr('final_train_cross_mean', final_train['cross_mean'])
        trial.set_user_attr('final_spatial_sum', float(spatial))
        trial.set_user_attr('final_prior_sum', float(prior))
        return validation['cross_mean']
    completed = sum(trial.state.is_finished() for trial in study.trials)
    remaining = max(0, trials - completed)
    try:
        study.optimize(objective, n_trials=remaining, n_jobs=1,
                       callbacks=[lambda current, _: export_study(current, output)])
    finally:
        export_study(study, output)
        assert sha256(cp_path) == manifest['checkpoint_sha256'], 'Reference checkpoint changed'
    print(json.dumps(dict(best_params=study.best_params, best_validation=study.best_value, output=str(output))), flush=True)


if __name__ == '__main__':
    main()
