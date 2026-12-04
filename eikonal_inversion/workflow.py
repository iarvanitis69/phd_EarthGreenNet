"""Gated, resumable independent inversion stages and persistent Optuna study."""
from __future__ import annotations

from copy import deepcopy
from datetime import datetime
import json
import logging
from pathlib import Path
import shutil
import time
import fcntl

import h5py
import numpy as np
import optuna
from scipy.optimize import minimize
from scipy.special import expit
import yaml

from .config import load_config, PROJECT_CONFIG
from .layout import code_signature_matches
from .selection import validate_preprocessing
from .data import load_grid, read_arrivals, split_events, dataset_counts
from .objective import Objective
from .plots import history_plots, result_plots, optuna_plots
from .storage import (write_json, signature, save_checkpoint, write_result,
                      write_history_hdf5, json_default)
from .verification import (homogeneous_test, synthetic_gradient_test, synthetic_recovery,
                           check_gradient, reciprocity_test)

LOG = logging.getLogger('arrival_inversion')
STAGES = ('synthetic_tests', 'gradient_verification', 'pilot', 'optuna', 'training', 'validation', 'test')


class Stopped(RuntimeError):
    """Cooperative interruption; the last accepted iterate remains on disk."""


class Run:
    """A run owns immutable inputs/configuration and all of its output artifacts."""
    def __init__(self, preprocessing: Path, config_path: Path | None = None,
                 run_dir: Path | None = None, output_root: Path | None = None):
        self.preprocessing = validate_preprocessing(preprocessing)
        if run_dir:
            self.folder = run_dir.resolve()
            saved_config = self.folder/'eikonal_inversion.yaml'
            if not saved_config.exists():
                saved_config = self.folder/'config.yaml'  # legacy snapshot, read only
            self.config = load_config(saved_config)
            if config_path and load_config(config_path) != self.config:
                raise ValueError('Resume uses the saved YAML; a different configuration requires a new run.')
        else:
            self.config = load_config(config_path)
            parent = output_root or (self.preprocessing/'output')
            self.folder = parent / ('EIKONAL_INVERSION_'+datetime.now().strftime('%Y-%m-%d_%H-%M-%S'))
            self.folder.mkdir(parents=True, exist_ok=False)
            (self.folder/'eikonal_inversion.yaml').write_text(yaml.safe_dump(self.config, sort_keys=False), encoding='utf-8')
            shutil.copyfile(self.preprocessing/'config.yaml', self.folder/'preprocessing_configuration.yaml')
        for stage in STAGES:
            (self.folder/stage).mkdir(exist_ok=True)
        self.lock = (self.folder/'.lock').open('a')
        try:
            fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            self.lock.close()
            raise RuntimeError('This inversion run is already active in another process.') from None
        handler = logging.FileHandler(self.folder/'run.log', encoding='utf-8')
        handler.setFormatter(logging.Formatter('%(asctime)s %(levelname)s %(message)s'))
        LOG.addHandler(handler)
        self.handler = handler
        LOG.info('Run outputs: %s; requested device=%s', self.folder, self.config['device'])
        LOG.info('Loading voxel_info.hd5 and reference velocity model.')
        self.grid = load_grid(self.preprocessing, self.config['bounds'], self.config['reference_velocity_model'])
        LOG.info('Voxel grid loaded: shape=%s; spacing_km=%s', self.grid.shape, self.grid.spacing.tolist())
        self.events, audit = read_arrivals(self.preprocessing, self.grid, self.config['max_pick_spread_seconds'])
        LOG.info('Preparing training/validation/test event memberships.')
        self.splits, split_report = split_events(self.preprocessing, self.events, self.config['seed'], self.config['pilot_fraction'])
        memberships = {name: set(ids) for name, ids in self.splits.items()}
        self.datasets = {name: [e for e in self.events if e.id in ids] for name, ids in memberships.items()}
        LOG.info('Checking input file fingerprints before numerical verification.')
        self.input_signature = signature([self.preprocessing/n for n in ('boundaries.hd5', 'voxel_info.hd5', 'config.yaml')],
                                         dict(configuration=self.config, splits=self.splits))
        sources = list(Path(__file__).parent.glob('*.py'))
        self.code_signature = signature(sorted(sources), {})
        self.layout_record = Path(__file__).with_name('layout_compatibility.json')
        manifest_path = self.folder/'manifest.json'
        if manifest_path.exists():
            manifest = json.loads(manifest_path.read_text())
            if (manifest['input_signature'] != self.input_signature or not code_signature_matches(manifest['code_signature'], self.code_signature, self.layout_record)
                    or manifest['preprocessing'] != str(self.preprocessing)):
                raise ValueError('Inputs, splits, implementation or configuration changed. Resume is refused; create a new run.')
        else:
            if run_dir:
                raise ValueError('Cannot resume a directory without a valid inversion manifest.')
            write_json(manifest_path, dict(preprocessing=str(self.preprocessing), input_signature=self.input_signature,
                                           code_signature=self.code_signature, created=datetime.now().isoformat()))
        write_json(self.folder/'datasets.json', self.splits)
        audit['splits'] = {name: dataset_counts(values) for name, values in self.datasets.items()}
        audit['split_policy'] = split_report
        audit['grid'] = dict(shape=list(self.grid.shape), spacing_km=self.grid.spacing,
                             origin_km=self.grid.origin, physical_depth_range_km=[self.grid.depth.min(), self.grid.depth.max()])
        audit['reference_velocity_model'] = self.config['reference_velocity_model']
        write_json(self.folder/'input_audit.json', audit)
        self.source_mode = 'events'
        if self.complete('gradient_verification'):
            self.source_mode = json.loads((self.folder/'gradient_verification/report.json').read_text())['source_mode']
        LOG.info('Input audit: %s', json.dumps(audit['splits']))
        LOG.info('Run outputs: %s', self.folder)

    def close(self) -> None:
        LOG.removeHandler(self.handler)
        self.handler.close()
        fcntl.flock(self.lock, fcntl.LOCK_UN)
        self.lock.close()

    def complete(self, stage: str) -> bool:
        path = self.folder/stage/'complete.json'
        if not path.exists(): return False
        value = json.loads(path.read_text())
        if value.get('input_signature') != self.input_signature or not code_signature_matches(value.get('code_signature'), self.code_signature, self.layout_record):
            raise ValueError(f'Stale verification/results for stage {stage}.')
        required = {'synthetic_tests': ['report.json'], 'gradient_verification': ['report.json'],
                    'optuna': ['best.json', 'study.sqlite3'],
                    'pilot': ['result.hd5'], 'training': ['result.hd5'],
                    'validation': ['result.hd5'], 'test': ['result.hd5']}
        if any(not (path.parent/name).exists() for name in required[stage]):
            raise ValueError(f'Incomplete artifacts for marked-complete stage {stage}.')
        return True

    def mark_complete(self, stage: str) -> None:
        write_json(self.folder/stage/'complete.json', dict(input_signature=self.input_signature,
                                                          code_signature=self.code_signature,
                                                          completed=datetime.now().isoformat()))

    def require(self, *stages: str) -> None:
        for stage in stages:
            if not self.complete(stage):
                raise RuntimeError(f'Required stage {stage} has not passed. Run that stage first; bypass is prohibited.')

    def check_stop(self) -> None:
        if (self.folder/'STOP').exists():
            raise Stopped('STOP requested. Remove the STOP file and resume the same run.')

    def objective(self, dataset: str, mode: str | None = None) -> Objective:
        return Objective(self.grid, self.datasets[dataset], self.config, mode or self.source_mode)

    def verify(self) -> None:
        if not self.complete('synthetic_tests'):
            folder = self.folder/'synthetic_tests'
            report = dict(homogeneous=homogeneous_test(self.config))
            LOG.info('Homogeneous convergence: %s', report['homogeneous'])
            for label, noise in [('clean', 0.), ('noisy', self.config['verification']['synthetic_noise_s'])]:
                self.check_stop()
                LOG.info('Synthetic recovery %s started (no real-data optimization).', label)
                result, arrays = synthetic_recovery(self.config, noise)
                report[label] = result
                with h5py.File(folder/(label+'.hd5'), 'w') as handle:
                    handle.attrs['report_json'] = json.dumps(result)
                    for key, value in arrays.items():
                        if key != 'history': handle.create_dataset(key, data=value)
                write_json(folder/(label+'_history.json'), arrays['history'])
                LOG.info('Synthetic %s: %s', label, result)
            report['passed'] = all(report[name]['passed'] for name in ('homogeneous', 'clean', 'noisy'))
            write_json(folder/'report.json', report)
            self.synthetic_plots()
            if not report['passed']:
                raise RuntimeError('Synthetic accuracy/recovery gate failed. Real inversion is prohibited; see synthetic_tests/report.json.')
            self.mark_complete('synthetic_tests')
        self.require('synthetic_tests')
        if self.complete('gradient_verification'): return
        folder = self.folder/'gradient_verification'
        report = dict(synthetic=synthetic_gradient_test(self.config))
        # A fixed representative real training event checks the actual geometry,
        # interpolation, slowness bounds and arrival loss before any inversion.
        event = max(self.datasets['pilot'], key=lambda e: len(e.stations))
        objective = Objective(self.grid, [event], self.config)
        a = np.random.default_rng(self.config['seed']).normal(0, .13, self.grid.shape)
        try:
            report['real_geometry'] = check_gradient(objective, a, self.config)
        finally:
            objective.close()
        report['reciprocity'] = reciprocity_test(self.grid, self.datasets['training']+self.datasets['validation'], self.config)
        unique_station_locations = {(sid, *xyz) for e in self.datasets['training'] for sid, xyz in zip(e.stations, e.receivers)}
        request = self.config['solver']['source_mode']
        use_stations = request != 'events' and report['reciprocity']['passed'] and len(unique_station_locations) < len(self.datasets['training'])
        self.source_mode = 'stations' if use_stations else 'events'
        report['source_mode'] = self.source_mode
        report['passed'] = report['synthetic']['passed'] and report['real_geometry']['passed']
        report['device'] = self.config['device']
        if self.config['device'] == 'gpu':
            report['cpu_gpu_agreement'] = self.cpu_gpu_check(event, a)
            report['passed'] = report['passed'] and report['cpu_gpu_agreement']['passed']
        write_json(folder/'report.json', report)
        if request == 'stations' and not use_stations:
            raise RuntimeError('Requested reciprocal station solves failed their numerical gate. Use source_mode: auto/events in a new run.')
        if not report['passed']:
            raise RuntimeError('Discrete-adjoint gradient gate failed; real inversion is prohibited.')
        self.mark_complete('gradient_verification')
        LOG.info('Verification passed. Device=%s, source_mode=%s; reciprocity passed=%s',
                 self.config['device'], self.source_mode, report['reciprocity']['passed'])

    def cpu_gpu_check(self, event, a) -> dict:
        values = []
        for device in ('cpu', 'gpu'):
            config = deepcopy(self.config); config['device'] = device; config['solver']['workers'] = 1
            objective = Objective(self.grid, [event], config)
            try: values.append(objective.evaluate(a))
            finally: objective.close()
        error = float(np.max(np.abs(values[0].gradient-values[1].gradient)))
        prediction_error = float(np.max(np.abs(values[0].predicted[0]-values[1].predicted[0])))
        return dict(passed=bool(np.allclose(values[0].gradient, values[1].gradient, rtol=1e-6, atol=1e-8)
                                and prediction_error < 1e-8), max_gradient_error=error,
                    max_predicted_delta_error_s=prediction_error)

    def synthetic_plots(self) -> None:
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(2, 2, figsize=(10, 7))
        for row, name in enumerate(('clean', 'noisy')):
            with h5py.File(self.folder/'synthetic_tests'/f'{name}.hd5') as handle:
                truth, recovered = handle['true_slowness'][()], handle['recovered_slowness'][()]
            axes[row, 0].scatter(truth.ravel(), recovered.ravel(), s=9)
            axes[row, 0].plot([truth.min(), truth.max()], [truth.min(), truth.max()], 'k--')
            axes[row, 0].set(xlabel='True S (s/km)', ylabel='Recovered S (s/km)', title=name)
            history = json.loads((self.folder/'synthetic_tests'/f'{name}_history.json').read_text())
            axes[row, 1].semilogy([r['arrival'] for r in history])
            axes[row, 1].set(xlabel='Objective evaluation', ylabel='Arrival loss (s²)', title=name)
        fig.tight_layout(); fig.savefig(self.folder/'synthetic_tests/recovery.png', dpi=140); plt.close(fig)

    def fit(self, folder: Path, dataset: str, lambda1: float, lambda2: float,
            max_iterations: int, trial=None, pilot: bool = False) -> dict:
        """L-BFGS restart from last accepted iterate, with explicit lost-curvature semantics."""
        folder.mkdir(parents=True, exist_ok=True)
        self.check_stop()
        training = self.objective(dataset)
        validation = self.objective('validation')
        zero = np.zeros(self.grid.shape)
        a, start_iteration = zero, 0
        if (folder/'checkpoint.npz').exists():
            with np.load(folder/'checkpoint.npz', allow_pickle=False) as checkpoint:
                a = checkpoint['a']; start_iteration = int(checkpoint['iteration'])
            LOG.info('Resume %s at accepted iteration %d; L-BFGS curvature history is rebuilt.', folder.name, start_iteration)
        cache: dict = {}
        iteration = start_iteration
        started = time.perf_counter()

        def loss(flat):
            self.check_stop()
            current = flat.reshape(self.grid.shape)
            evaluation = training.evaluate(current, lambda1, lambda2)
            cache['a'], cache['evaluation'] = flat.copy(), evaluation
            return evaluation.metrics['total'], evaluation.gradient.ravel()

        def accepted(flat, initial_row=False):
            nonlocal iteration
            if not initial_row: iteration += 1
            if 'a' not in cache or not np.array_equal(flat, cache['a']): loss(flat)
            ev = cache['evaluation']
            row = dict(ev.metrics, iteration=iteration, wall_elapsed_s=time.perf_counter()-started)
            if (initial_row or (not pilot and iteration % self.config['optimizer']['validation_every'] == 0)):
                row['validation_arrival'] = validation.evaluate(flat, gradient=False).metrics['arrival']
                if trial is not None:
                    trial.report(row['validation_arrival'], iteration)
            save_checkpoint(folder, flat.reshape(self.grid.shape), iteration, row)
            with (folder/'history.jsonl').open('a', encoding='utf-8') as stream:
                stream.write(json.dumps(row, default=json_default)+'\n')
            LOG.info('%s %s', folder.name, json.dumps(row, default=json_default))
            self.check_stop()

        try:
            initial = training.evaluate(zero, lambda1, lambda2, False)
            initial_validation = validation.evaluate(zero, gradient=False).metrics
            if not (folder/'checkpoint.npz').exists():
                loss(a.ravel()); accepted(a.ravel(), True)
            remaining = max_iterations-start_iteration
            if remaining > 0:
                result = minimize(loss, a.ravel(), method='L-BFGS-B', jac=True, callback=accepted,
                                  options=dict(maxiter=remaining, ftol=self.config['optimizer']['ftol'],
                                               gtol=self.config['optimizer']['gtol'],
                                               maxls=self.config['optimizer']['max_line_search']))
                a = result.x.reshape(self.grid.shape)
                termination, success = str(result.message), bool(result.success)
                if result.status == 2 or not np.isfinite(result.fun):
                    write_json(folder/'optimizer_failure.json', dict(message=termination, status=int(result.status)))
                    raise RuntimeError(f'L-BFGS failed: {termination}. Last accepted checkpoint preserved.')
            else:
                termination, success = 'Configured total iteration budget reached before resume', False
            final = training.evaluate(a, lambda1, lambda2)
            final_validation = validation.evaluate(a, gradient=False).metrics
            sigmoid = expit(a)
            threshold = self.config['diagnostics']['bound_sigmoid_threshold']
            metadata = dict(termination=termination, optimizer_converged=success,
                            iterations=iteration, max_iterations=max_iterations,
                            initial_validation=initial_validation, final_validation=final_validation,
                            input_signature=self.input_signature, elapsed_s=time.perf_counter()-started,
                            distance_weighted_spatial=self.config['distance_weighted_spatial'],
                            near_bound_fraction=float(np.mean((sigmoid < threshold) | (sigmoid > 1-threshold))),
                            bound_sigmoid_threshold=threshold,
                            resume_semantics='Accepted a and iteration retained; SciPy L-BFGS curvature rebuilt on restart.',
                            dataset=dataset, source_mode=self.source_mode, device=self.config['device'])
            sensitivity = None
            if dataset == 'training' and trial is None:
                sensitivity = training.sensitivity(a, self.config['diagnostics']['sensitivity_probes'], self.config['seed'])
                metadata['sensitivity_probes'] = self.config['diagnostics']['sensitivity_probes']
                metadata['sensitivity_seed'] = self.config['seed']
            write_result(folder/'result.hd5', self.grid, a, self.datasets[dataset], initial, final, metadata, sensitivity)
            rows = [json.loads(line) for line in (folder/'history.jsonl').read_text().splitlines()]
            write_history_hdf5(folder/'history.hd5', rows)
            history_plots(folder); result_plots(folder, folder/'result.hd5')
            write_json(folder/'summary.json', dict(metadata=metadata, initial=initial.metrics, final=final.metrics))
            return dict(a=a, training=final.metrics, validation=final_validation, metadata=metadata)
        finally:
            training.close(); validation.close()

    def pilot(self) -> None:
        self.require('synthetic_tests', 'gradient_verification')
        if self.complete('pilot'): return
        result = self.fit(self.folder/'pilot', 'pilot', 0., 0., self.config['pilot']['max_iterations'], pilot=True)
        initial = json.loads((self.folder/'pilot/summary.json').read_text())['initial']['arrival']
        if (result['training']['arrival'] >= initial or np.linalg.norm(result['a']) == 0
                or not np.isfinite(result['training']['gradient_norm'])):
            raise RuntimeError('Pilot did not produce a finite improving model; Optuna remains blocked.')
        self.mark_complete('pilot')

    def tune(self) -> None:
        self.require('synthetic_tests', 'gradient_verification', 'pilot')
        if self.complete('optuna'): return
        folder = self.folder/'optuna'
        study = optuna.create_study(storage='sqlite:///'+str((folder/'study.sqlite3').resolve()),
                                    study_name='arrival_regularization', direction='minimize', load_if_exists=True,
                                    sampler=optuna.samplers.TPESampler(seed=self.config['seed']))
        target = self.config['optuna']['trials']
        while sum(t.state == optuna.trial.TrialState.COMPLETE for t in study.trials) < target:
            self.check_stop()
            running = [t for t in study.trials if t.state == optuna.trial.TrialState.RUNNING]
            if len(running) > 1:
                raise RuntimeError('More than one running trial found; concurrent use of this inversion run is prohibited.')
            if running:
                trial = optuna.trial.Trial(study, running[0]._trial_id)
            else:
                trial = study.ask()
            baseline = trial.number == 0
            l1 = 0. if baseline else trial.suggest_float('lambda1', self.config['optuna']['lambda1_min'], self.config['optuna']['lambda1_max'], log=True)
            l2 = 0. if baseline else trial.suggest_float('lambda2', self.config['optuna']['lambda2_min'], self.config['optuna']['lambda2_max'], log=True)
            trial.set_user_attr('lambda1', l1); trial.set_user_attr('lambda2', l2)
            trial.set_user_attr('baseline', baseline)
            trial_folder = folder/f'trial_{trial.number:04d}'
            LOG.info('Optuna trial %d lambda1=%g lambda2=%g', trial.number, l1, l2)
            result = self.fit(trial_folder, 'training', l1, l2, self.config['optuna']['max_iterations'], trial=trial)
            value = result['validation']['arrival']
            trial.set_user_attr('training_arrival', result['training']['arrival'])
            study.tell(trial, value)
            self.export_trials(study)
        best = study.best_trial
        write_json(folder/'best.json', dict(trial=best.number, lambda1=best.user_attrs['lambda1'],
                                           lambda2=best.user_attrs['lambda2'], validation_arrival=best.value,
                                           objective='validation arrival only; never total loss or test',
                                           trials_including_baseline=target))
        self.export_trials(study)
        self.mark_complete('optuna')

    def export_trials(self, study) -> None:
        rows = [dict(trial=t.number, state=t.state.name, lambda1=t.user_attrs.get('lambda1'),
                     lambda2=t.user_attrs.get('lambda2'), validation_arrival=t.value,
                     training_arrival=t.user_attrs.get('training_arrival')) for t in study.trials]
        folder = self.folder/'optuna'
        write_json(folder/'trials.json', rows)
        with h5py.File(folder/'trials.hd5', 'w') as handle:
            for key in ('trial', 'lambda1', 'lambda2', 'validation_arrival', 'training_arrival'):
                handle.create_dataset(key, data=[np.nan if r[key] is None else r[key] for r in rows])
        optuna_plots(folder, rows)

    def train(self) -> None:
        self.require('synthetic_tests', 'gradient_verification', 'pilot', 'optuna')
        if not self.complete('training'):
            best = json.loads((self.folder/'optuna/best.json').read_text())
            self.fit(self.folder/'training', 'training', best['lambda1'], best['lambda2'], self.config['training']['max_iterations'])
            self.mark_complete('training')
        self.assess('validation')

    def assess(self, dataset: str) -> None:
        self.require('synthetic_tests', 'gradient_verification', 'pilot', 'optuna', 'training')
        if dataset == 'test': self.require('validation')
        if self.complete(dataset): return
        best = json.loads((self.folder/'optuna/best.json').read_text())
        with h5py.File(self.folder/'training/result.hd5') as handle:
            a = handle['model/final_a'][()]
        objective = self.objective(dataset)
        try:
            initial = objective.evaluate(np.zeros(self.grid.shape), best['lambda1'], best['lambda2'], False)
            final = objective.evaluate(a, best['lambda1'], best['lambda2'], False)
        finally:
            objective.close()
        metadata = dict(frozen_model=True, optimizer_used=False, hyperparameters_frozen=True,
                        training_input_signature=self.input_signature,
                        distance_weighted_spatial=self.config['distance_weighted_spatial'])
        write_result(self.folder/dataset/'result.hd5', self.grid, a, self.datasets[dataset], initial, final, metadata)
        write_json(self.folder/dataset/'summary.json', final.metrics)
        result_plots(self.folder/dataset, self.folder/dataset/'result.hd5')
        self.mark_complete(dataset)
        LOG.info('%s frozen-model evaluation: %s', dataset, final.metrics)

    def execute(self, stage: str) -> None:
        """Explicit stages never skip their prerequisites; all advances in order."""
        if stage == 'audit': return
        if stage == 'verify': self.verify()
        elif stage == 'pilot': self.pilot()
        elif stage == 'optuna': self.tune()
        elif stage == 'training': self.train()
        elif stage == 'test': self.assess('test')
        elif stage == 'all':
            self.verify(); self.pilot(); self.tune(); self.train(); self.assess('test')
        else: raise ValueError(stage)
