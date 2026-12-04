"""Run exploration, Optuna selection, final fitting and independent testing."""
import argparse
import csv
import json
import os
import pickle
import random
from collections import defaultdict
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import optuna
import torch

from .__main__ import resolve_device
from .data import load_event_splits, load_rays, station_pairs
from .model import EarthGreenNet
from .profiles import velocity_slowness
from .tune import evaluate, train_epoch
from .control import OptunaStopped, stop_requested
from .strategy import frequency_plan, epoch_budget, select_band, observation_count, strategy_config
from .configuration import read_settings, write_settings
from .architecture import architecture_name, load_problem, make_model
from .dispersion import dispersion_settings


_progress_callback = ContextVar('earthgreen_progress_callback', default=None)


@contextmanager
def progress_sink(callback):
    """Forward this worker's progress without redirecting process-wide stdout."""
    token = _progress_callback.set(callback)
    try:
        yield
    finally:
        _progress_callback.reset(token)


def log(stage, **fields):
    record = dict(stage=stage, **fields)
    print(json.dumps(record, allow_nan=False), flush=True)
    callback = _progress_callback.get()
    if callback is not None:
        callback(record)


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def save_checkpoint(path, value):
    temporary = path.with_suffix(path.suffix+'.tmp')
    torch.save(value, temporary)
    temporary.replace(path)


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
                                             (getattr(ray,'indices',np.empty(0,dtype=np.int64)), getattr(ray,'lengths',np.empty(0)), ray.frequencies, ray.phase))
    return groups, tensors


def save_state(path, model, ids, xyz, *, include_grid=False):
    with torch.no_grad():
        slowness = model.slowness().cpu().numpy().reshape(-1)
        a = model.a.detach().cpu().numpy().reshape(-1)
    state = dict(voxel_id=ids, xyz_km=xyz, a=a, slowness_s_per_km=slowness,
                 velocity_km_per_s=1 / slowness)
    if hasattr(model,'beta'):
        state.update(beta=float(model.beta.detach()),a0=model.reference_logits().detach().cpu().numpy().reshape(-1),
                     reference_frequency_hz=float(model.reference_frequency_hz))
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
    for key in ('cross', 'full_cross', 'total', 'validation_cross', 'validation_active_cross'):
        if key in history[0]:
            axes[0].plot(epochs, [row[key] for row in history], label=key)
    for key in ('spatial', 'prior', 'validation_spatial', 'validation_prior'):
        if key in history[0]:
            axes[1].plot(epochs, [row[key] for row in history], label=key)
    if 'beta' in history[0]:
        beta_axis=axes[0].twinx()
        beta_axis.plot(epochs,[row['beta'] for row in history],color='black',linestyle=':',label='beta')
        beta_axis.set_ylabel('Beta');beta_axis.legend(loc='lower right')
    axes[0].set_ylabel('Data and training objective')
    axes[1].set_ylabel('Unweighted regularizers')
    axes[1].set_xlabel('Epoch')
    for ax in axes:
        ax.legend()
        ax.grid(alpha=.2)
    fig.savefig(path, dpi=150)
    plt.close(fig)


@torch.no_grad()
def evaluate_epoch(model, events, tensors, prior_indices):
    model.eval()
    cross = evaluate(model, events, tensors)['cross_mean']
    spatial, prior = model.regularization(prior_indices=prior_indices)
    return dict(validation_cross=cross, validation_spatial=float(spatial),
                validation_prior=float(prior))


def validate_epoch(model, events, tensors, prior_indices):
    return evaluate_epoch(model, events, tensors, prior_indices)



def training_support(train,grid,settings,device):
    ids,_,edges=grid
    represented=np.full(len(ids),architecture_name(settings)=='eikonal',dtype=bool)
    if architecture_name(settings)=='fnn':
        for pairs in train.values():
            for first,second,_,_ in pairs:
                represented[first.indices]=True;represented[second.indices]=True
    return edges[represented[edges].all(axis=1)],torch.as_tensor(np.flatnonzero(represented),device=device)


def selected_beta(output,settings):
    if not dispersion_settings(settings)['enabled']:return None
    folder=Path(output)/'pilot_training/beta_search/best.json'
    if not folder.is_file():folder=Path(output)/'exploration/beta_search/best.json'
    summary=json.loads(folder.read_text())
    value=float(summary['beta_best'])
    if not np.isfinite(value) or value<0:raise ValueError('Missing or invalid pilot beta selection')
    return value


def dispersive_pilot(input_file,output,pilot_folder,settings,velocity_config,manifest,event_ids,device,managed):
    from .beta_search import search_beta
    # No validation/test phases are loaded anywhere in these two pilot substages.
    observations,ids,xyz,edges,geometry=load_problem(input_file,event_ids,velocity_config,settings)
    profiles,velocity_metadata=velocity_slowness(velocity_config,xyz[:,2])
    groups,tensors=prepare_observations(observations,event_ids,device)
    groups=select_band(groups,.5,30.)
    if not observation_count(groups):raise ValueError('Beta search requires nonempty pilot observations')
    output.mkdir(parents=True,exist_ok=managed)
    if not managed:write_settings(output,settings)
    write_json(output/'datasets.json',dict(manifest,velocity_model=velocity_metadata))
    pilot_folder.mkdir()
    seed_run(settings['seed'])
    fit_edges,prior_indices=training_support(groups,(ids,xyz,edges),settings,device)
    model=make_model(profiles,fit_edges,settings,geometry,beta_initial=0.).to(device)
    save_state(pilot_folder/'beta_search_initial_state.npz',model,ids,xyz)
    beta=search_beta(pilot_folder/'beta_search',model,groups,tensors,settings,prior_indices,log)
    _,history,_,_=fit('exploration',pilot_folder,groups,tensors,profiles,(ids,xyz,edges),settings,device,
        epoch_budget(settings,'pilot'),(0.,0.),geometry=geometry,beta_initial=beta,prepared=True,select_best=False)
    return history


def fit(stage, folder, train, tensors, profiles, grid, settings, device, epochs, weights,
        *, validation=None, trial=None, resume=False, select_best=True, geometry=None, beta_initial=None, prepared=False):
    """Fit or resume a model, preserving the best post-update validation checkpoint."""
    purpose = 'pilot' if stage == 'exploration' else 'fit'
    plan = frequency_plan(settings, purpose, epochs)
    train = select_band(train, .5, 30.)
    if validation is not None: validation = select_band(validation, .5, 30.)
    bands = [(row, select_band(train, row['low_hz'], row['high_hz']),
              select_band(validation, row['low_hz'], row['high_hz']) if validation is not None else None) for row in plan]
    if any(not observation_count(active) for _, active, _ in bands):
        raise ValueError('A frequency substage has no valid training observations')
    if validation is not None and any(not observation_count(valid) for _, _, valid in bands):
        raise ValueError('A frequency substage has no valid validation observations')
    seed_run(settings['seed'])
    ids, xyz, edges = grid
    fit_edges,prior_indices=training_support(train,grid,settings,device)
    model = make_model(profiles, fit_edges, settings, geometry, beta_initial=beta_initial).to(device)
    optimizer = torch.optim.Adam(model.parameters(), **settings['adam'])
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, **settings['scheduler'])
    lambda1, lambda2 = weights
    if prepared and any((folder/name).exists() for name in ('checkpoint.pt','history.jsonl','initial_state.npz')):
        raise ValueError('Prepared pilot already contains training results')
    folder.mkdir(exist_ok=resume or prepared)
    if not resume:
        save_state(folder / 'initial_state.npz', model, ids, xyz)
    history = []
    best_cross, best_epoch = float('inf'), None
    patience = settings['optuna'].get('early_stopping_patience', 0) if validation is not None and select_best else 0
    epochs_without_improvement = 0
    checkpoint = dict(voxel_ids=ids, coordinates_km=xyz, seed=settings['seed'],
                      lambda1=lambda1, lambda2=lambda2, training_events=list(train),
                      validation_events=list(validation) if validation is not None else [],
                      prior_indices=prior_indices.cpu(), frequency_plan=plan, architecture=architecture_name(settings))
    if hasattr(model,'beta'):
        checkpoint.update(frequency_dependent_slowness=dispersion_settings(settings),beta_initial=beta_initial)
    start_epoch = 1
    if resume:
        saved = torch.load(folder/'checkpoint.pt', map_location='cpu', weights_only=False)
        if (saved.get('resume_version') != 1 or saved['max_epochs'] != epochs
                or saved['early_stopping_patience'] != patience
                or saved.get('frequency_plan') != plan
                or saved.get('architecture','fnn') != architecture_name(settings)
                or saved.get('frequency_dependent_slowness') != checkpoint.get('frequency_dependent_slowness')
                or saved.get('beta_initial') != checkpoint.get('beta_initial')
                or any(saved[key] != checkpoint[key] for key in ('seed','lambda1','lambda2','training_events','validation_events'))):
            raise ValueError('Checkpoint is incompatible with this training configuration')
        np.testing.assert_array_equal(saved['voxel_ids'], ids)
        np.testing.assert_array_equal(saved['coordinates_km'], xyz)
        model.load_state_dict(saved['model'])
        optimizer.load_state_dict(saved['optimizer'])
        scheduler.load_state_dict(saved['scheduler'])
        history = [json.loads(line) for line in (folder/'history.jsonl').read_text().splitlines()]
        if [row['epoch'] for row in history] != list(range(1,saved['epoch']+1)):
            raise ValueError('History and resumable checkpoint epochs do not match')
        best_epoch, best_cross = saved['best_epoch'], saved['best_validation_cross']
        epochs_without_improvement = saved['epochs_without_improvement']
        random.setstate(saved['rng']['python'])
        np.random.set_state(saved['rng']['numpy'])
        torch.set_rng_state(saved['rng']['torch'])
        if saved['rng']['cuda'] is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(saved['rng']['cuda'])
        start_epoch = saved['epoch']+1
    log(stage, status='resumed' if resume else 'started', epochs=epochs, next_epoch=start_epoch,
        lambda1=lambda1, lambda2=lambda2, events=len(train), output=str(folder),
        requested_device=settings['device'], device=str(model.a.device),
        solver=getattr(model, 'solver_backend', 'fixed_ray_sum'),
        **({'beta':float(model.beta.detach())} if hasattr(model,'beta') else {}))

    def persist(epoch):
        current_stage = next(row for row in plan if row['start'] <= epoch <= row['end'])
        save_checkpoint(folder/'checkpoint.pt', dict(checkpoint, model=model.state_dict(), epoch=epoch,
            frequency_substage=current_stage['index'], substage_epoch=epoch-current_stage['start']+1,
            resume_version=1, max_epochs=epochs, early_stopping_patience=patience,
            best_epoch=best_epoch, best_validation_cross=best_cross,
            epochs_without_improvement=epochs_without_improvement,
            optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
            rng=dict(python=random.getstate(), numpy=np.random.get_state(), torch=torch.get_rng_state(),
                     cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None)))

    with (folder / 'history.jsonl').open('a' if resume else 'w', encoding='utf-8') as stream:
        for epoch in range(start_epoch, epochs + 1):
            if resume and patience and epochs_without_improvement >= patience:
                break
            substage, active, active_valid = next(item for item in bands if item[0]['start'] <= epoch <= item[0]['end'])
            eligible = substage['index'] == len(plan)
            if eligible and epoch == substage['start']:
                epochs_without_improvement = 0
            model.train()
            lr = optimizer.param_groups[0]['lr']
            record = dict(train_epoch(model, optimizer, active, tensors, lambda1, lambda2,
                                 prior_indices=prior_indices))
            # Report all curves at the same post-update parameters; evaluations are no-grad.
            active_metrics = evaluate_epoch(model, active, tensors, prior_indices)
            full_metrics = active_metrics if len(plan)==1 else evaluate_epoch(model, train, tensors, prior_indices)
            record.update(cross=active_metrics['validation_cross'], full_cross=full_metrics['validation_cross'],
                spatial=active_metrics['validation_spatial'], prior=active_metrics['validation_prior'])
            record['total'] = record['cross'] + lambda1*record['spatial'] + lambda2*record['prior']
            record['full_total'] = record['full_cross'] + lambda1*record['spatial'] + lambda2*record['prior']
            record.update(epoch=epoch, lr=lr, frequency_substage=substage['index'],
                substage_epoch=epoch-substage['start']+1, low_hz=substage['low_hz'], high_hz=substage['high_hz'],
                observations=observation_count(active), full_observations=observation_count(train), selection_eligible=eligible)
            scheduler.step()
            if validation is not None:
                diagnostics = validate_epoch(model, validation, tensors, prior_indices)
                record.update(diagnostics)
                score = diagnostics['validation_cross']
                record['validation_active_cross'] = (diagnostics if len(plan)==1 else evaluate_epoch(model, active_valid, tensors, prior_indices))['validation_cross']
                record.update(validation_observations=observation_count(active_valid), validation_full_observations=observation_count(validation))
                record['validation_total'] = record['validation_active_cross'] + lambda1*record['validation_spatial'] + lambda2*record['validation_prior']
                record['validation_full_total'] = score + lambda1*record['validation_spatial'] + lambda2*record['validation_prior']
                log('validation', fit=stage, trial=trial.number if trial is not None else None, epoch=epoch, **diagnostics)
                if trial is not None: trial.report(score, epoch)
                if eligible and score < best_cross:
                    best_cross, best_epoch = score, epoch
                    epochs_without_improvement = 0
                    save_checkpoint(folder / 'best_checkpoint.pt', dict(checkpoint, model=model.state_dict(), epoch=epoch,
                                    validation_cross=score))
                    save_state(folder / 'best_state.npz', model, ids, xyz)
                elif eligible:
                    epochs_without_improvement += 1
            record['epochs_without_improvement'] = epochs_without_improvement
            log(stage, max_epochs=epochs, **record)
            stream.write(json.dumps(record, allow_nan=False) + '\n')
            stream.flush()
            history.append(record)
            persist(epoch)
            if trial is not None and stop_requested(folder.parent.parent):
                log(stage, status='stopping_by_user', epoch=epoch, best_epoch=best_epoch)
                break
            if patience and epochs_without_improvement >= patience:
                log(stage, status='early_stopping', epoch=epoch, patience=patience,
                    best_epoch=best_epoch, best_validation_cross=best_cross)
                break
    completed_epochs = history[-1]['epoch']
    save_state(folder / 'final_state.npz', model, ids, xyz, include_grid=stage == 'final_training')
    save_curves(folder / 'loss_curves.png', history)
    selection = {}
    if validation is not None and best_epoch is not None:
        selection.update(best_epoch=best_epoch, best_validation_cross=best_cross)
    log(stage, status='complete', epochs=completed_epochs, max_epochs=epochs, **selection)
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


def select_hyperparameters(output, train, valid, tensors, profiles, grid, settings, device, ranges, *, resume=False, geometry=None, beta_initial=None):
    tuning = settings['optuna']
    seed = settings['seed']
    log('optuna_selection', status='resuming' if resume else 'started', **ranges)
    sampler_path = output/'sampler.pkl'
    if resume:
        with sampler_path.open('rb') as stream:
            sampler = pickle.load(stream)
    else:
        sampler = optuna.samplers.TPESampler(seed=seed, **tuning['sampler'])
    study = optuna.create_study(direction='minimize', study_name='earthgreen_workflow',
        storage='sqlite:///' + (output/'study.sqlite3').as_posix(), sampler=sampler, load_if_exists=resume)
    if not study.trials:
        study.enqueue_trial({}, user_attrs={'baseline': True})

    def objective(trial):
        baseline = trial.user_attrs.get('baseline', False)
        weights = tuple(0. if baseline else trial.suggest_float(key, *ranges[key]['bounds'], log=True)
                        for key in ('lambda1', 'lambda2'))
        trial.set_user_attr('weights', dict(zip(('lambda1', 'lambda2'), weights)))
        stage = 'optuna_baseline' if baseline else f'optuna_trial_{trial.number}'
        folder = output/f'trial_{trial.number:03d}'
        continuing = resume and (folder/'checkpoint.pt').is_file()
        trial.set_user_attr('stop_reason', None)
        if continuing:
            trial.set_user_attr('resume_count', trial.user_attrs.get('resume_count', 0)+1)
        if stop_requested(output.parent):
            raise OptunaStopped('Optuna stopped before the next epoch.')
        _, _, epoch, score = fit(stage, folder, train, tensors, profiles, grid,
            settings, device, epoch_budget(settings, 'fit'), weights, validation=valid, trial=trial, geometry=geometry, beta_initial=beta_initial,
            **({'resume': True} if continuing else {}))
        trial.set_user_attr('best_epoch', epoch)
        trial.set_user_attr('best_validation_cross', score if epoch is not None else None)
        if stop_requested(output.parent):
            raise OptunaStopped('Optuna stopped by user. Trials and resumable checkpoints are preserved.')
        return score

    def save_sampler():
        temporary = sampler_path.with_suffix('.tmp')
        with temporary.open('wb') as stream:
            pickle.dump(study.sampler, stream, protocol=pickle.HIGHEST_PROTOCOL)
        temporary.replace(sampler_path)

    try:
        while sum(t.state == optuna.trial.TrialState.COMPLETE for t in study.trials) < tuning['trials']+1:
            if stop_requested(output.parent):
                raise OptunaStopped('Optuna stopped between trials. Completed trials are preserved.')
            pending = [t for t in study.trials if t.state == optuna.trial.TrialState.RUNNING]
            if len(pending) > 1:
                raise ValueError('More than one unfinished trial; cannot resume safely')
            if pending and not resume:
                raise ValueError('An unfinished trial requires Resume')
            # Optuna's Trial constructor accepts its persistent database identity;
            # ask/tell keeps that same trial RUNNING across cooperative Stop/Resume.
            trial = optuna.trial.Trial(study, pending[0]._trial_id) if pending else study.ask()
            try:
                score = objective(trial)
            except OptunaStopped:
                trial.set_user_attr('stop_reason', 'user_stop')
                save_sampler()
                raise
            except BaseException:
                study.tell(trial, state=optuna.trial.TrialState.FAIL)
                raise
            else:
                study.tell(trial, score)
                save_sampler()
    finally:
        save_sampler()
        with (output/'trials.csv').open('w', newline='', encoding='utf-8') as stream:
            writer = csv.writer(stream)
            writer.writerow(['trial', 'state', 'baseline', 'lambda1', 'lambda2',
                             'best_epoch', 'best_validation_cross'])
            for trial in study.trials:
                weights = trial.user_attrs.get('weights', {})
                writer.writerow([trial.number, trial.state.name, trial.user_attrs.get('baseline', False),
                    weights.get('lambda1'), weights.get('lambda2'), trial.user_attrs.get('best_epoch'),
                    trial.value if trial.state == optuna.trial.TrialState.COMPLETE else trial.user_attrs.get('best_validation_cross')])
    return study.best_trial


STAGES = ('exploration', 'optuna', 'final', 'validation', 'test')


def run(input_file, output, settings, velocity_config, *, stage='all', managed=False, resume=False):
    if resume and stage != 'optuna':
        raise ValueError('Resume is supported only for the Optuna stage')
    pilot_folder = output / ('pilot_training' if managed else 'exploration')
    optuna_folder = output / 'optuna' if managed else output
    training_folder = output / ('training' if managed else 'final')
    test_folder = output / 'test' if managed else output
    ranges_file = pilot_folder / 'search_ranges.json' if managed else output / 'search_ranges.json'
    best_file = optuna_folder / 'best.json'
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
    patience = tuning.get('early_stopping_patience', 0)
    if type(patience) is not int or patience < 0:
        raise ValueError('optuna.early_stopping_patience must be a nonnegative integer (0 disables it)')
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
    if dispersion_settings(settings)['enabled'] and not splits.get('pilot'):
        raise ValueError('Frequency-dependent pilot requires the published pilot_training_set')
    size = max(1, round(len(splits['training']) * exploration['fraction']))
    exploratory_ids = splits.get('pilot') or sorted(np.random.default_rng(seed).choice(
        splits['training'], size, replace=False).tolist())
    if settings.get('final_training', {}).get('include_validation', False):
        raise ValueError('Validation must remain held out from parameter updates')
    final_ids = splits['training']
    manifest = dict(seed=seed, input_file=str(input_file), **splits,
                    exploration=exploratory_ids, final_training=final_ids,
                    velocity_config=str(velocity_config), device=str(device))
    if architecture_name(settings)=='eikonal':
        from .eikonal_data import geometry_dependency
        from .diagnose_gradients import sha256
        dependency=geometry_dependency(input_file,settings)
        manifest.update(architecture='eikonal',geometry_inputs={str(dependency):sha256(dependency)} if dependency is not None else {})
    if 'exploration' not in selected:
        saved = json.loads((output / 'datasets.json').read_text(encoding='utf-8'))
        if any(saved.get(key) != value for key, value in manifest.items()):
            raise ValueError('Input archive, event splits, seed, velocity config or device differs from the saved run')
        saved_settings = read_settings(output)
        if saved_settings != settings:
            raise ValueError('Training configuration differs from the saved run')
        required, existing = {
            'optuna': (ranges_file.relative_to(output), (optuna_folder / 'study.sqlite3').relative_to(output)),
            'final': (best_file.relative_to(output), training_folder.relative_to(output)),
            'validation': ((training_folder / 'final_state.npz').relative_to(output), Path('validation/final/validation.json')),
            'test': (Path('validation/final/validation.json'), (test_folder / 'test.json').relative_to(output)),
        }[stage]
        if not (output / required).is_file():
            raise ValueError(f'Stage {stage} requires {output / required}')
        if (output / existing).exists() and not resume:
            raise ValueError(f'Stage {stage} already has output at {output / existing}')

    log('dataset_split', status='complete', **{name: len(events) for name, events in splits.items()},
        exploration=len(exploratory_ids), final_training=len(final_ids))

    if 'exploration' in selected and dispersion_settings(settings)['enabled']:
        history=dispersive_pilot(input_file,output,pilot_folder,settings,velocity_config,manifest,exploratory_ids,device,managed)
        write_json(ranges_file,exploration_ranges(history,exploration))
        selected=tuple(name for name in selected if name!='exploration')
        if not selected:return
        saved=json.loads((output/'datasets.json').read_text())

    if stage not in ('test', 'validation'):
        fit_ids = sorted(set((exploratory_ids if stage == 'exploration' else splits['training']) + splits['validation']))
        rays, ids, xyz, edges, geometry = load_problem(input_file, fit_ids, velocity_config, settings)
        profiles, velocity_metadata = velocity_slowness(velocity_config, xyz[:, 2])
        grid = ids, xyz, edges
        groups, tensors = prepare_observations(rays, fit_ids, device)
        if 'exploration' in selected:
            output.mkdir(parents=True, exist_ok=managed)
            if not managed:
                write_settings(output, settings)
            write_json(output / 'datasets.json', dict(manifest, velocity_model=velocity_metadata))
        elif saved.get('velocity_model') != velocity_metadata:
            raise ValueError('Velocity model differs from the saved run')

    if 'exploration' in selected:
        _, history, _, _ = fit('exploration', pilot_folder,
                               {name: groups[name] for name in exploratory_ids}, tensors,
                               profiles, grid, settings, device, epoch_budget(settings, 'pilot'), (0., 0.),
                               validation={name: groups[name] for name in splits['validation']}, select_best=False, geometry=geometry)
        write_json(ranges_file, exploration_ranges(history, exploration))

    if 'optuna' in selected:
        ranges = json.loads(ranges_file.read_text(encoding='utf-8'))
        train = {name: groups[name] for name in splits['training']}
        valid = {name: groups[name] for name in splits['validation']}
        optuna_folder.mkdir(parents=True, exist_ok=True)
        best = select_hyperparameters(optuna_folder, train, valid, tensors, profiles, grid,
                                      settings, device, ranges, geometry=geometry, beta_initial=selected_beta(output,settings), **({'resume': True} if resume else {}))
        summary = dict(seed=seed, best_trial=best.number, best_epoch=best.user_attrs['best_epoch'],
                       best_validation_cross=best.value, **best.user_attrs['weights'])
        write_json(best_file, summary)
        log('optuna_selection', status='complete', **summary)

    if 'final' in selected:
        best = json.loads(best_file.read_text(encoding='utf-8'))
        fit('final_training', training_folder, {name: groups[name] for name in final_ids},
            tensors, profiles, grid, settings, device, best['best_epoch'],
            (best['lambda1'], best['lambda2']), validation={name: groups[name] for name in splits['validation']}, select_best=False, geometry=geometry,beta_initial=selected_beta(output,settings))

    if 'validation' in selected:
        expected_velocity = saved['velocity_model'] if stage == 'validation' else velocity_metadata
        evaluate_test(input_file, output, splits['validation'], velocity_config, expected_velocity, device,
                      training_folder=training_folder, test_folder=output/'validation/final', set_name='validation', settings=settings)

    if 'test' in selected:
        expected_velocity = saved['velocity_model'] if stage == 'test' else velocity_metadata
        evaluate_test(input_file, output, splits['test'], velocity_config, expected_velocity, device,
                      training_folder=training_folder, test_folder=test_folder, settings=settings)


def evaluate_test(input_file, output, event_ids, velocity_config, expected_velocity, device, *,
                  training_folder=None, test_folder=None, set_name='test', settings=None):
    training_folder = training_folder or output / 'final'
    test_folder = test_folder or output
    log(set_name, status='started', events=len(event_ids))
    with np.load(training_folder / 'final_state.npz') as state:
        ids, xyz, fitted_a = state['voxel_id'], state['xyz_km'], state['a']
        fitted_beta=float(state['beta']) if 'beta' in state else None
    settings = settings or {}
    test_rays, test_ids, test_xyz, test_edges, geometry = load_problem(input_file, event_ids, velocity_config, settings)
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
    if dispersion_settings(settings)['enabled'] and fitted_beta is None:raise ValueError('Missing trained beta in final state')
    test_model = make_model(test_profiles, test_edges, settings, geometry,beta_initial=fitted_beta).to(device)
    if test_shared:
        with torch.no_grad():
            test_model.a.view(-1)[target] = torch.as_tensor(fitted_a[source], device=device)
    test_model.eval()
    test_groups = select_band(test_groups, .5, 30.)
    test = evaluate(test_model, test_groups, test_tensors)
    test_folder.mkdir(parents=True, exist_ok=True)
    save_state(test_folder / (set_name+'_state.npz'), test_model, test_ids, test_xyz)
    write_json(test_folder / (set_name+'.json'), dict(event_ids=event_ids, **test))
    log(set_name, status='complete', **test)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('file', type=Path, nargs='?', help='Tensor Data HDF5; omit to open the GUI')
    parser.add_argument('--config', type=Path, default=Path('configuration.yaml'))
    parser.add_argument('--output', type=Path,
                        help='Existing run directory for continuation, or override for a new run')
    parser.add_argument('--stage', choices=('all', *STAGES), default='all',
                        help='Run one stage or the full workflow (default: all)')
    args = parser.parse_args()
    if args.file is None:
        from .gui import main as gui_main
        gui_main()
        return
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
        settings = read_settings(config_file)
        velocity_config = settings['velocity_config']
        velocity_config = ((config_file.resolve().parent / velocity_config) if velocity_config
                           else input_file.parent / 'config.yaml')
        log('run', stage_selection=args.stage, configuration=str(config_file), output=str(output))
        run(input_file, output, settings, velocity_config, stage=args.stage)
    except (ValueError, KeyError, OSError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
