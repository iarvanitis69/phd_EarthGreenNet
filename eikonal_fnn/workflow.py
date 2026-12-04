"""Independent FNN experiments using the unchanged arrival inversion functions."""
from __future__ import annotations

from copy import deepcopy
from datetime import datetime
import fcntl
import json
import logging
import os
from pathlib import Path
import shutil
import time

import h5py
import numpy as np
import optuna
import torch
import yaml

from eikonal_inversion.config import load_config as load_physical
from eikonal_inversion.layout import code_signature_matches
from eikonal_inversion.selection import validate_preprocessing
from eikonal_inversion.data import load_grid, read_arrivals, split_events, dataset_counts
from eikonal_inversion.objective import Objective
from eikonal_inversion.plots import result_plots, optuna_plots
from eikonal_inversion.storage import signature, write_json, write_result, write_history_hdf5
from eikonal_inversion.verification import homogeneous_test, synthetic_gradient_test, reciprocity_test, synthetic_grid, synthetic_events
from .config import CONFIG_PATH, load_config
from .model import CoordinateFNN, AdjointLoss, LossContext, parameter_count, verify_network_gradients

LOG = logging.getLogger('eikonal_fnn')


class Stopped(RuntimeError):
    """Last completed epoch and optimizer state remain available for resume."""


def saved_physical_config(folder: Path) -> Path:
    for name in ('eikonal_inversion.yaml', 'config.yaml'):
        if (folder/name).exists(): return folder/name
    raise ValueError('Baseline run has no saved inversion configuration.')


class Run:
    """Separate FNN output namespace, immutable splits, gated verification/test."""
    def __init__(self, preprocessing: Path, config_path: Path | None = None,
                 run_dir: Path | None = None, baseline_run: Path | None = None,
                 output_root: Path | None = None):
        self.preprocessing = validate_preprocessing(preprocessing)
        source = (config_path or CONFIG_PATH).resolve()
        if run_dir:
            self.folder = run_dir.resolve()
            self.config = load_config(self.folder/'eikonal_fnn.yaml')
            self.physical = load_physical(self.folder/'eikonal_inversion.yaml')
            if config_path and load_config(config_path) != self.config:
                raise ValueError('Resume uses its saved FNN configuration; create a new run for changes.')
            if baseline_run and str(baseline_run.resolve()) != self.config['baseline_run']:
                raise ValueError('Cannot change baseline while resuming.')
        else:
            self.config = load_config(source)
            if baseline_run: self.config['baseline_run'] = str(baseline_run.resolve())
            elif self.config['baseline_run']:
                self.config['baseline_run'] = str((source.parent/self.config['baseline_run']).resolve())
            physical_path = ((source.parent/self.config['inversion_config']).resolve())
            self.physical = load_physical(saved_physical_config(Path(self.config['baseline_run']))
                                          if self.config['baseline_run'] else physical_path)
        self.baseline = Path(self.config['baseline_run']) if self.config['baseline_run'] else None
        self.physical['device'] = self.config['device']
        torch.set_num_threads(self.config['torch_threads'])
        if self.config['device'] == 'gpu':
            from eikonal_inversion.cuda_solver import require_cuda
            require_cuda()
        self.device = torch.device('cuda:0' if self.config['device'] == 'gpu' else 'cpu')
        self.grid = load_grid(self.preprocessing, self.physical['bounds'], self.physical['reference_velocity_model'])
        LOG.info('Loading the same reliable UTC P picks and voxel geometry as direct inversion.')
        self.events, audit = read_arrivals(self.preprocessing, self.grid, self.physical['max_pick_spread_seconds'])
        self.splits, split_policy = split_events(self.preprocessing, self.events, self.physical['seed'], self.physical['pilot_fraction'])
        self.source_mode = 'events'
        self.lambdas = (self.config['lambda1'], self.config['lambda2'])
        if self.baseline:
            manifest = json.loads((self.baseline/'manifest.json').read_text())
            if Path(manifest['preprocessing']).resolve() != self.preprocessing:
                raise ValueError('Baseline and FNN must use the same preprocessing directory.')
            published = json.loads((self.baseline/'datasets.json').read_text())
            if self.splits != published:
                raise ValueError('Baseline and FNN event memberships differ; comparison refused.')
            original_config = load_physical(saved_physical_config(self.baseline))
            expected = signature([self.preprocessing/n for n in ('boundaries.hd5', 'voxel_info.hd5', 'config.yaml')],
                                 dict(configuration=original_config, splits=published))
            if expected != manifest['input_signature']:
                raise ValueError('Baseline inputs have changed since that inversion run.')
            if (self.baseline/'training/result.hd5').exists():
                with h5py.File(self.baseline/'training/result.hd5') as handle:
                    metrics = handle['metrics/final'].attrs
                    self.lambdas = (float(metrics['lambda1']), float(metrics['lambda2']))
            elif (self.baseline/'optuna/best.json').exists():
                best = json.loads((self.baseline/'optuna/best.json').read_text())
                self.lambdas = (best['lambda1'], best['lambda2'])
            if (self.baseline/'gradient_verification/report.json').exists():
                self.source_mode = json.loads((self.baseline/'gradient_verification/report.json').read_text())['source_mode']
        memberships = {name: set(ids) for name, ids in self.splits.items()}
        self.datasets = {name: [e for e in self.events if e.id in ids] for name, ids in memberships.items()}
        self.input_signature = signature([self.preprocessing/n for n in ('boundaries.hd5', 'voxel_info.hd5', 'config.yaml')],
                                         dict(physical=self.physical, fnn=self.config, splits=self.splits,
                                              common_lambdas=self.lambdas, source_mode=self.source_mode))
        code = list(Path(__file__).parent.glob('*.py')) + list(Path(__file__).parents[1].joinpath('eikonal_inversion').glob('*.py'))
        self.code_signature = signature(sorted(code), {})
        self.layout_record = Path(__file__).with_name('layout_compatibility.json')
        if not run_dir:
            parent = (output_root or self.preprocessing/'output').resolve()
            self.folder = parent/('EIKONAL_FNN_'+datetime.now().strftime('%Y-%m-%d_%H-%M-%S-%f'))
            self.folder.mkdir(parents=True, exist_ok=False)
            (self.folder/'eikonal_fnn.yaml').write_text(yaml.safe_dump(self.config, sort_keys=False))
            (self.folder/'eikonal_inversion.yaml').write_text(yaml.safe_dump(self.physical, sort_keys=False))
            shutil.copyfile(self.preprocessing/'config.yaml', self.folder/'preprocessing_configuration.yaml')
        self.lock = (self.folder/'.lock').open('a')
        try: fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            self.lock.close(); raise RuntimeError('This FNN run is already active.') from None
        self.handler = logging.FileHandler(self.folder/'run.log', encoding='utf-8')
        self.handler.setFormatter(logging.Formatter('%(asctime)s %(levelname)s %(message)s'))
        LOG.addHandler(self.handler)
        manifest_path = self.folder/'manifest.json'
        if run_dir:
            old = json.loads(manifest_path.read_text())
            if old['input_signature'] != self.input_signature or not code_signature_matches(old['code_signature'], self.code_signature, self.layout_record):
                self.close(); raise ValueError('FNN inputs, baseline coefficients or implementation changed; resume refused.')
        else:
            write_json(manifest_path, dict(preprocessing=str(self.preprocessing), baseline_run=str(self.baseline) if self.baseline else None,
                                           input_signature=self.input_signature, code_signature=self.code_signature,
                                           common_lambda1=self.lambdas[0], common_lambda2=self.lambdas[1]))
        write_json(self.folder/'datasets.json', self.splits)
        audit['splits'] = {name: dataset_counts(values) for name, values in self.datasets.items()}
        audit['split_policy'] = split_policy
        write_json(self.folder/'input_audit.json', audit)
        self.settings = dict(hidden_layers=self.config['hidden_layers'], activation=self.config['activation'],
                             learning_rate=self.config['learning_rate'], lambda1=self.lambdas[0], lambda2=self.lambdas[1])
        LOG.info('FNN output: %s; device=%s; common lambdas=%s; splits=%s', self.folder, self.device, self.lambdas, audit['splits'])

    def close(self) -> None:
        LOG.removeHandler(self.handler); self.handler.close()
        fcntl.flock(self.lock, fcntl.LOCK_UN); self.lock.close()

    def complete(self, stage: str) -> bool:
        path = self.folder/stage/'complete.json'
        if not path.exists(): return False
        data = json.loads(path.read_text())
        if data['input_signature'] != self.input_signature or not code_signature_matches(data['code_signature'], self.code_signature, self.layout_record):
            raise RuntimeError('Stale FNN results; verification must not be bypassed.')
        return True

    def mark(self, stage: str) -> None:
        write_json(self.folder/stage/'complete.json', dict(input_signature=self.input_signature, code_signature=self.code_signature))

    def require(self, *stages: str) -> None:
        for stage in stages:
            if not self.complete(stage): raise RuntimeError(f'Required FNN stage not completed: {stage}')

    def check_stop(self) -> None:
        if (self.folder/'STOP').exists(): raise Stopped('Remove STOP before resuming the same FNN run.')

    def model(self, settings: dict | None = None) -> CoordinateFNN:
        settings = settings or self.settings
        return CoordinateFNN(self.grid, settings['hidden_layers'], settings['activation'], self.config['seed']).to(self.device)

    def objective(self, dataset: str) -> Objective:
        return Objective(self.grid, self.datasets[dataset], self.physical, self.source_mode)

    def verify(self) -> None:
        if self.complete('verification'): return
        folder = self.folder/'verification'; folder.mkdir(exist_ok=True)
        report = dict(homogeneous=homogeneous_test(self.physical), voxel_adjoint=synthetic_gradient_test(self.physical))
        event = max(self.datasets['pilot'], key=lambda e: len(e.stations))
        objective = Objective(self.grid, [event], self.physical, self.source_mode)
        model = self.model()
        with torch.no_grad(): initial = model().cpu().numpy()
        report['initial_a_zero'] = bool(np.array_equal(initial, np.zeros(self.grid.shape)))
        try:
            report['network_real_geometry'] = verify_network_gradients(
                model, objective, self.physical['verification']['gradient_relative_tolerance'],
                self.physical['verification']['gradient_absolute_tolerance'])
        finally: objective.close()
        grid = synthetic_grid((3, 4, 3))
        synthetic = Objective(grid, synthetic_events(grid, count=2), self.physical)
        try:
            small = CoordinateFNN(grid, [5, 5], 'tanh', self.config['seed']).to(self.device)
            report['network_synthetic'] = verify_network_gradients(small, synthetic)
        finally: synthetic.close()
        report['reciprocity'] = reciprocity_test(self.grid, self.datasets['pilot'], self.physical)
        if self.source_mode == 'stations' and not report['reciprocity']['passed']:
            report['station_mode_valid'] = False
        else: report['station_mode_valid'] = True
        if self.config['device'] == 'gpu':
            from .verification import cpu_gpu_check
            report['cpu_gpu'] = cpu_gpu_check(self.physical)
        report['passed'] = (report['homogeneous']['passed'] and report['voxel_adjoint']['passed']
                            and report['initial_a_zero'] and report['station_mode_valid']
                            and report['network_real_geometry']['passed'] and report['network_synthetic']['passed']
                            and report.get('cpu_gpu', {}).get('passed', True))
        write_json(folder/'report.json', report)
        if not report['passed']: raise RuntimeError('FNN discrete-adjoint/weight-gradient verification failed; training prohibited.')
        self.mark('verification'); LOG.info('FNN verification passed; only weights and biases will be optimized.')

    def checkpoint(self, folder: Path, model, optimizer, epoch: int, settings: dict) -> None:
        path = folder/'checkpoint.tmp.pt'
        torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(), epoch=epoch,
                        settings=settings, input_signature=self.input_signature), path)
        os.replace(path, folder/'checkpoint.pt')

    def fit(self, folder: Path, settings: dict, epochs: int, trial=None) -> dict:
        """Full training events, reference initialization, train-only Adam gradients."""
        self.require('verification'); self.check_stop(); folder.mkdir(parents=True, exist_ok=True)
        model = self.model(settings)
        optimizer = torch.optim.Adam(model.parameters(), lr=settings['learning_rate'])
        start_epoch = 0
        if (folder/'checkpoint.pt').exists():
            saved = torch.load(folder/'checkpoint.pt', map_location=self.device, weights_only=False)
            if saved['settings'] != settings or saved['input_signature'] != self.input_signature:
                raise ValueError('Checkpoint architecture, coefficients or inputs mismatch.')
            model.load_state_dict(saved['model']); optimizer.load_state_dict(saved['optimizer']); start_epoch = saved['epoch']
        training, validation = self.objective('training'), self.objective('validation')
        lambdas = (settings['lambda1'], settings['lambda2'])
        context = LossContext(training)
        weights = next(model.parameters()).new_tensor([1., *lambdas])
        zero = np.zeros(self.grid.shape)
        started = time.perf_counter()
        try:
            initial = training.evaluate(zero, *lambdas, False)
            initial_validation = validation.evaluate(zero, *lambdas, False)
            if not (folder/'checkpoint.pt').exists():
                self.checkpoint(folder, model, optimizer, 0, settings)
                with (folder/'history.jsonl').open('w') as stream:
                    stream.write(json.dumps(dict(initial.metrics, iteration=0, epoch=0,
                                                 validation_arrival=initial_validation.metrics['arrival']))+'\n')
            for epoch in range(start_epoch+1, epochs+1):
                self.check_stop(); optimizer.zero_grad(set_to_none=True)
                losses = AdjointLoss.apply(model(), context)
                total = losses @ weights
                total.backward()
                gradients = [p.grad for p in model.parameters()]
                if any(g is None or not bool(torch.isfinite(g).all()) for g in gradients):
                    raise FloatingPointError('Non-finite or missing FNN gradient; no optimizer update performed.')
                norm = float(torch.sqrt(sum(g.square().sum() for g in gradients)))
                optimizer.step()
                with torch.no_grad(): field = model().cpu().numpy()
                current = training.evaluate(field, *lambdas, False)
                valid = validation.evaluate(field, *lambdas, False)
                row = dict(current.metrics, iteration=epoch, epoch=epoch, network_gradient_norm=norm,
                           gradient_norm=norm, validation_arrival=valid.metrics['arrival'],
                           validation_rmse_ms=valid.metrics['rmse_ms'], trainable_parameters=parameter_count(model),
                           wall_elapsed_s=time.perf_counter()-started)
                with (folder/'history.jsonl').open('a') as stream: stream.write(json.dumps(row)+'\n')
                self.checkpoint(folder, model, optimizer, epoch, settings)
                if trial is not None: trial.report(valid.metrics['arrival'], epoch)
                LOG.info('%s %s', folder.name, json.dumps(row))
            with torch.no_grad(): field = model().cpu().numpy()
            final = training.evaluate(field, *lambdas, True)
            final_validation = validation.evaluate(field, *lambdas, False)
            metadata = dict(experiment='independent_optuna' if trial is not None or folder.name == 'tuned_training' else 'common_regularization',
                            settings=settings, epochs=epochs, elapsed_s=time.perf_counter()-started,
                            trainable_parameters=parameter_count(model), voxel_count=field.size,
                            source_mode=self.source_mode, device=str(self.device),
                            distance_weighted_spatial=self.physical['distance_weighted_spatial'],
                            initialization='zero output weights/bias; a=0, S=S_ref; hidden weights Xavier',
                            input_signature=self.input_signature)
            write_result(folder/'result.hd5', self.grid, field, self.datasets['training'], initial, final, metadata)
            self.decorate_result(folder/'result.hd5', model, settings)
            rows = [json.loads(line) for line in (folder/'history.jsonl').read_text().splitlines()]
            # The shared writer expects numeric missing entries as NaN. At
            # epoch zero no parameter gradient has been computed yet.
            write_history_hdf5(folder/'history.hd5', [
                {key: (np.nan if value is None else value) for key, value in row.items()} for row in rows])
            write_json(folder/'summary.json', dict(initial=initial.metrics, final=final.metrics,
                       initial_validation=initial_validation.metrics, final_validation=final_validation.metrics, metadata=metadata))
            self.history_plots(folder, rows); result_plots(folder, folder/'result.hd5')
            return dict(settings=settings, validation_arrival=final_validation.metrics['arrival'])
        finally: training.close(); validation.close()

    def decorate_result(self, path: Path, model: CoordinateFNN, settings: dict) -> None:
        with h5py.File(path, 'a') as handle:
            handle.attrs['format'] = 'coordinate_fnn_arrival_eikonal_v1'
            handle.attrs['parameters'] = 'FNN weights and biases only; a and S are computed fields'
            handle.attrs['trainable_parameters'] = parameter_count(model)
            handle.attrs['network_settings_json'] = json.dumps(settings)
            group = handle.require_group('network')
            for name, value in model.state_dict().items(): group.create_dataset(name, data=value.detach().cpu().numpy())

    @staticmethod
    def history_plots(folder: Path, rows: list[dict]) -> None:
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(2, 3, figsize=(12, 7))
        for axis, key in zip(axes.ravel(), ('arrival', 'spatial', 'prior', 'total', 'rmse_ms', 'network_gradient_norm')):
            axis.plot([r['epoch'] for r in rows], [r.get(key, np.nan) for r in rows], label='training')
            if key == 'arrival':
                axis.plot([r['epoch'] for r in rows], [r['validation_arrival'] for r in rows], label='validation'); axis.legend()
            axis.set(xlabel='Epoch', ylabel=key); axis.grid(alpha=.2)
        fig.tight_layout(); fig.savefig(folder/'learning_curves.png', dpi=140); plt.close(fig)

    def train(self, tuned: bool = False) -> None:
        self.require('verification')
        stage = 'tuned_training' if tuned else 'training'
        if self.complete(stage): return
        settings = self.settings
        if tuned:
            self.require('optuna')
            settings = json.loads((self.folder/'optuna/best.json').read_text())['settings']
        self.fit(self.folder/stage, settings, self.config['epochs'])
        self.mark(stage)

    def tune(self) -> None:
        self.require('verification', 'training')
        if not self.config['optuna']['enabled']: raise RuntimeError('Optuna is disabled in eikonal_fnn.yaml.')
        if self.complete('optuna'): return
        folder = self.folder/'optuna'; folder.mkdir(exist_ok=True)
        study = optuna.create_study(storage='sqlite:///'+str(folder/'study.sqlite3'), study_name='fnn_arrival',
                                    direction='minimize', load_if_exists=True,
                                    sampler=optuna.samplers.TPESampler(seed=self.config['seed']))
        cfg = self.config['optuna']
        while sum(t.state == optuna.trial.TrialState.COMPLETE for t in study.trials) < cfg['trials']:
            self.check_stop()
            pending = [t for t in study.trials if t.state == optuna.trial.TrialState.RUNNING]
            if len(pending) > 1: raise RuntimeError('Concurrent FNN trials in one run are prohibited.')
            trial = optuna.trial.Trial(study, pending[0]._trial_id) if pending else study.ask()
            settings = dict(learning_rate=trial.suggest_float('learning_rate', cfg['learning_rate_min'], cfg['learning_rate_max'], log=True),
                            activation=trial.suggest_categorical('activation', cfg['activations']),
                            lambda1=self.lambdas[0], lambda2=self.lambdas[1])
            depth = trial.suggest_categorical('depth', cfg['depths'])
            width = trial.suggest_categorical('width', cfg['widths'])
            settings['hidden_layers'] = [width]*depth
            if cfg['tune_regularization']:
                for name in ('lambda1', 'lambda2'):
                    settings[name] = trial.suggest_float(name, cfg[name+'_min'], cfg[name+'_max'], log=True)
            trial.set_user_attr('settings', settings)
            result = self.fit(folder/f'trial_{trial.number:04d}', settings, cfg['epochs'], trial)
            study.tell(trial, result['validation_arrival'])
            rows = [dict(trial=t.number, validation_arrival=t.value, state=t.state.name,
                         lambda1=t.user_attrs.get('settings', {}).get('lambda1'),
                         lambda2=t.user_attrs.get('settings', {}).get('lambda2'),
                         settings=t.user_attrs.get('settings')) for t in study.trials]
            write_json(folder/'trials.json', rows); optuna_plots(folder, rows)
        write_json(folder/'best.json', dict(trial=study.best_trial.number, validation_arrival=study.best_value,
                                           settings=study.best_trial.user_attrs['settings'],
                                           objective='validation arrival only; independent secondary experiment'))
        self.mark('optuna')

    def assess(self) -> None:
        self.require('verification', 'training')
        if self.config['optuna']['enabled']: self.require('optuna', 'tuned_training')
        for experiment in ('training', 'tuned_training') if self.config['optuna']['enabled'] else ('training',):
            for dataset in ('validation', 'test'):
                stage = f'{experiment}/{dataset}'
                if self.complete(stage): continue
                folder = self.folder/stage; folder.mkdir(parents=True, exist_ok=True)
                with h5py.File(self.folder/experiment/'result.hd5') as handle:
                    settings = json.loads(handle.attrs['network_settings_json'])
                model = self.model(settings)
                saved = torch.load(self.folder/experiment/'checkpoint.pt', map_location=self.device, weights_only=False)
                model.load_state_dict(saved['model']); model.eval()
                with torch.no_grad(): field = model().cpu().numpy()
                objective = self.objective(dataset)
                try:
                    initial = objective.evaluate(np.zeros(self.grid.shape), settings['lambda1'], settings['lambda2'], False)
                    final = objective.evaluate(field, settings['lambda1'], settings['lambda2'], False)
                finally: objective.close()
                metadata = dict(frozen_model=True, optimizer_used=False, settings=settings,
                                distance_weighted_spatial=self.physical['distance_weighted_spatial'])
                write_result(folder/'result.hd5', self.grid, field, self.datasets[dataset], initial, final, metadata)
                self.decorate_result(folder/'result.hd5', model, settings)
                result_plots(folder, folder/'result.hd5'); self.mark(stage)
                LOG.info('%s: %s', stage, final.metrics)

    def compare(self) -> None:
        from .comparison import compare
        self.require('training', 'training/validation', 'training/test')
        compare(self)

    def execute(self, stage: str) -> None:
        if stage == 'audit': return
        if stage == 'verify': self.verify()
        elif stage == 'train': self.train()
        elif stage == 'optuna': self.tune()
        elif stage == 'tuned-training': self.train(True)
        elif stage == 'test': self.assess()
        elif stage == 'compare': self.compare()
        elif stage == 'all':
            self.verify(); self.train()
            if self.config['optuna']['enabled']: self.tune(); self.train(True)
            self.assess()
            if self.baseline and (self.baseline/'training/result.hd5').exists(): self.compare()
        else: raise ValueError(stage)
