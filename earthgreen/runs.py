"""Training run discovery, dependency validation and reversible invalidation."""
from contextlib import contextmanager
from copy import deepcopy
from datetime import datetime
import fcntl
import json
from pathlib import Path
import re
import shutil
import sqlite3
import uuid

import numpy as np
import torch
import yaml

from .compact import load_tensor_data, physical_centers
from .diagnose_gradients import sha256
from .control import OptunaStopped, STOP_FILE
from .configuration import config_path, read_settings, write_settings
from .strategy import default_strategy, strategy_config
from .architecture import architecture_name
from .dispersion import dispersion_settings

STEPS = ('pilot', 'optuna', 'training', 'validation', 'test')
WORKFLOW_STAGES = dict(pilot='exploration', optuna='optuna', training='final', validation='validation', test='test')
DIRECTORIES = dict(pilot=('pilot_training',), optuna=('optuna', 'validation/optuna'), training=('training',), validation=('validation/final',), test=('test',))
DATE_PATTERN = re.compile(r'^(\d{4})[-_](\d{2})[-_](\d{2})[-_](\d{2})[-_:](\d{2})[-_:](\d{2})$')


def atomic_json(path, value):
    temporary = path.with_name('.'+path.name+'.'+uuid.uuid4().hex+'.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    temporary.replace(path)


def valid_preprocessing(directory):
    directory = Path(directory).resolve()
    match = DATE_PATTERN.fullmatch(directory.name)
    if match is None:
        raise ValueError('Preprocessing directory must have a datetime name')
    datetime(*map(int, match.groups()))
    source = directory/'tensor_data.hd5'
    try:
        data = load_tensor_data(source, set_name='all')
        physical_centers(data, directory/'config.yaml')
    except (KeyError,ValueError):
        from .eikonal_data import load_eikonal
        from .data import load_event_splits
        splits=load_event_splits(source)
        load_eikonal(source,sum((splits[key] for key in ('training','validation','test')),[]),directory/'config.yaml',{})
    return source


def discover_preprocessing(base):
    result = []
    for directory in sorted(Path(base).iterdir(), reverse=True):
        if directory.is_dir() and DATE_PATTERN.fullmatch(directory.name):
            try:
                valid_preprocessing(directory)
            except (OSError, ValueError, KeyError, TypeError, yaml.YAMLError):
                continue
            result.append(directory)
    return result


def training_runs(preprocessing):
    root = Path(preprocessing)/'output'
    paths = (p for prefix in ('NN_', 'FCN_', 'EIKONAL_') for p in root.glob(prefix+'*'))
    return sorted((p for p in paths if p.is_dir() and not p.is_symlink()), reverse=True)


def run_prefix(settings):
    if architecture_name(settings) == 'eikonal':
        return 'EIKONAL_'
    return 'FCN_' if strategy_config(settings)['name'] == 'frequency_continuation' else 'NN_'


def create_run(preprocessing, template, *, now=None, settings=None):
    source = valid_preprocessing(preprocessing)
    settings = read_settings(template) if settings is None else deepcopy(settings)
    if not isinstance(settings, dict):
        raise ValueError('Neural-network configuration must be a mapping')
    settings.setdefault('training_strategy', default_strategy())
    settings.setdefault('final_training', dict(include_validation=False))
    # Resolve relative velocity paths before copying the configuration into a run.
    velocity = settings.get('velocity_config')
    velocity = (Path(template).resolve().parent/velocity).resolve() if velocity else source.parent/'config.yaml'
    settings['velocity_config'] = str(velocity)
    json.dumps(settings, allow_nan=False)
    for key in ('seed', 'device', 'adam', 'scheduler', 'exploration', 'optuna'):
        if key not in settings:
            raise ValueError(f'Missing configuration field: {key}')
    prefix = run_prefix(settings)
    output = source.parent/'output'/(prefix+(now or datetime.now().astimezone()).strftime('%Y-%m-%d_%H-%M-%S'))
    output.parent.mkdir(exist_ok=True)
    output.mkdir(exist_ok=False) # Never merge two starts within the same second.
    write_settings(output, settings)
    atomic_json(output/'run.json', dict(version=1, input_file=str(source), created_at=datetime.now().astimezone().isoformat(), steps={}))
    return output


def delete_run(preprocessing, path):
    """Delete one explicitly selected managed run, never an input or active run."""
    preprocessing = Path(preprocessing).resolve()
    path = Path(path).absolute()
    root = preprocessing/'output'
    if (root.is_symlink() or path.is_symlink() or path.parent != root
            or not re.fullmatch(r'(?:NN|FCN|EIKONAL)_\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}', path.name)
            or not path.is_dir() or not (preprocessing/'tensor_data.hd5').is_file()):
        raise ValueError('Select a Training Run directly inside this preprocessing output folder')
    with (path/'.run.lock').open('a') as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError('Cannot delete an active Training Run') from None
        try:
            manifest_path = path/'run.json'
            if manifest_path.is_file():
                manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
                if Path(manifest['input_file']).resolve() != preprocessing/'tensor_data.hd5':
                    raise ValueError('Training Run belongs to a different preprocessing input')
                if any(step.get('status') == 'running' for step in manifest['steps'].values()):
                    raise ValueError('Cannot delete a run marked as running; stop the active execution first')
            shutil.rmtree(path)
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


class TrainingRun:
    def __init__(self, path):
        self.path = Path(path).resolve()
        self.manifest_path = self.path/'run.json'
        self.manifest = json.loads(self.manifest_path.read_text(encoding='utf-8'))
        self.input_file = Path(self.manifest['input_file']).resolve()
        if self.path.parent != self.input_file.parent/'output':
            raise ValueError('Training run does not belong to this preprocessing directory')
        self.settings = read_settings(self.path)
        if not isinstance(self.settings, dict):
            raise ValueError('Saved configuration must be a JSON object')
        value = self.settings.get('velocity_config')
        self.velocity_config = ((self.path/value).resolve() if value else self.input_file.parent/'config.yaml')

    def model_destination(self):
        """Keep the directory prefix consistent if an unstarted model was changed."""
        prefix = run_prefix(self.settings)
        if self.path.name.startswith(prefix):
            return self.path
        with self.lock():
            self.manifest=json.loads(self.manifest_path.read_text())
            if not self.manifest['steps'] and not any((self.path/folder).exists() for folder in ('pilot_training','optuna','training','validation','test')):
                destination=self.path.parent/(prefix+datetime.now().astimezone().strftime('%Y-%m-%d_%H-%M-%S'))
                if destination.exists():raise FileExistsError(destination)
                self.path.rename(destination)
                self.manifest['created_at']=datetime.now().astimezone().isoformat()
                atomic_json(destination/'run.json',self.manifest)
                return destination
            return create_run(self.input_file.parent,config_path(self.path))

    def eikonal_destination(self):
        """Compatibility for existing launchers."""
        return self.model_destination()

    @contextmanager
    def lock(self):
        with (self.path/'.run.lock').open('a') as handle:
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise ValueError('This Training Run is already running in another window') from None
            try:
                yield
            finally:
                fcntl.flock(handle, fcntl.LOCK_UN)

    def is_running(self):
        with (self.path/'.run.lock').open('a') as handle:
            try:
                fcntl.flock(handle,fcntl.LOCK_SH|fcntl.LOCK_NB)
            except BlockingIOError:
                return True
            fcntl.flock(handle,fcntl.LOCK_UN)
        return False

    def context(self):
        extra={}
        if architecture_name(self.settings)=='eikonal':
            from .eikonal_data import geometry_dependency
            geometry=geometry_dependency(self.input_file,self.settings)
            if geometry is not None:extra[str(geometry)]=sha256(geometry)
        return dict(geometry_inputs=extra,input=sha256(self.input_file), configuration=sha256(config_path(self.path)),
                    velocity_configuration=sha256(self.velocity_config),
                    scientific_code={name: sha256(Path(__file__).with_name(name)) for name in
                                     ('model.py','data.py','compact.py','profiles.py','tune.py','workflow.py','strategy.py','configuration.py','architecture.py','eikonal.py','eikonal_gpu.py','eikonal_data.py','dispersion.py','beta_search.py')})

    def statuses(self):
        try:
            current = self.context()
        except OSError:
            current = None
        result = {}
        records = self.manifest['steps']
        for index, step in enumerate(STEPS):
            record = records.get(step, {})
            dependencies = all(result[parent]['valid'] for parent in STEPS[:index])
            valid = (record.get('status') == 'complete' and dependencies and current is not None
                     and record.get('context') == current and bool(record.get('files')))
            if valid:
                valid = all((self.path/name).is_file() and sha256(self.path/name) == digest
                            for name, digest in record['files'].items())
            result[step] = dict(valid=bool(valid), runnable=dependencies and current is not None,
                                status='complete' if valid else ('stale' if record.get('status') == 'complete' else record.get('status', 'pending')),
                                error=record.get('error'))
        return result

    def save_configuration(self, text):
        value = yaml.safe_load(text)
        if not isinstance(value, dict):
            raise ValueError('Configuration must be a JSON object')
        with self.lock():
            write_settings(self.path, value)
        # Completed steps will show as stale because their configuration hash changed.

    def can_resume(self):
        record = self.manifest['steps'].get('optuna', {})
        if (record.get('status') != 'stopped' or not record.get('resume_supported')
                or not record.get('resume_files')):
            return False
        try:
            return (record['context'] == self.context() and self.statuses()['pilot']['valid']
                    and all((self.path/name).is_file() and sha256(self.path/name) == value
                            for name,value in record['resume_files'].items()))
        except OSError:
            return False

    def _archive_from(self, step):
        stamp = datetime.now().astimezone().strftime('%Y-%m-%d_%H-%M-%S_%f')
        history = self.path/'invalidated'/stamp
        for name in STEPS[STEPS.index(step):]:
            for directory in DIRECTORIES[name]:
                source = self.path/directory
                if source.exists():
                    history.mkdir(parents=True, exist_ok=True)
                    (history/directory).parent.mkdir(parents=True, exist_ok=True)
                    shutil.move(str(source), str(history/directory))
            previous = self.manifest['steps'].get(name)
            self.manifest['steps'][name] = dict(status='pending' if not previous or previous.get('status') == 'pending' else 'stale', invalidated_by=step, previous=previous)
        # Preserve stage-independent audit products on a pilot restart, too.
        if step == 'pilot':
            for name in ('datasets.json', 'used_freqs_of_pilot_training.json',
                         'used_freqs_of_training_and_validation.json',
                         'exploration_frequencies.json', 'fit_frequencies.json'):
                if (self.path/name).exists():
                    history.mkdir(parents=True, exist_ok=True)
                    shutil.move(str(self.path/name), str(history/name))

    def _validation_outputs(self):
        destination = self.path/'validation/optuna'
        destination.mkdir(parents=True, exist_ok=True)
        for history in sorted((self.path/'optuna').glob('trial_*/history.jsonl')):
            rows = []
            for line in history.read_text().splitlines():
                row = json.loads(line)
                rows.append({k: v for k, v in row.items() if k == 'epoch' or k.startswith('validation_')})
            atomic_json(destination/(history.parent.name+'.json'), rows)
        shutil.copyfile(self.path/'optuna/best.json', destination/'best.json')

    def _validated_files(self, step):
        required = {
            'pilot': ['datasets.json','pilot_training/checkpoint.pt','pilot_training/final_state.npz','pilot_training/history.jsonl','pilot_training/search_ranges.json'],
            'optuna': ['optuna/study.sqlite3','optuna/trials.csv','optuna/best.json','validation/optuna/best.json'],
            'training': ['training/checkpoint.pt','training/final_state.npz','training/history.jsonl'],
            'validation': ['validation/final/validation.json','validation/final/validation_state.npz'],
            'test': ['test/test.json','test/test_state.npz'],
        }[step]
        if step=='pilot' and dispersion_settings(self.settings)['enabled']:
            required += ['pilot_training/beta_search/best.json','pilot_training/beta_search/trials.csv',
                         'pilot_training/beta_search/study.sqlite3','pilot_training/beta_search/cross_vs_beta.png']
        for name in required:
            path = self.path/name
            if not path.is_file() or path.stat().st_size == 0:
                raise ValueError(f'Missing or empty required result: {name}')
        if step == 'pilot':
            ranges = json.loads((self.path/'pilot_training/search_ranges.json').read_text())
            for key in ('lambda1','lambda2'):
                low, high = ranges[key]['bounds']
                if not np.isfinite([low,high]).all() or not 0 < low < high:
                    raise ValueError('Invalid pilot search ranges')
        if step == 'optuna':
            with sqlite3.connect('file:' + str(self.path/'optuna/study.sqlite3') + '?mode=ro', uri=True) as db:
                if db.execute('PRAGMA quick_check').fetchone()[0] != 'ok' or not db.execute(
                        "SELECT COUNT(*) FROM trials WHERE state='COMPLETE'").fetchone()[0]:
                    raise ValueError('Optuna database has no valid completed trials')
            best = json.loads((self.path/'optuna/best.json').read_text())
            if (not isinstance(best['best_epoch'], int) or best['best_epoch'] < 1
                    or not np.isfinite([best['lambda1'],best['lambda2'],best['best_validation_cross']]).all()
                    or min(best['lambda1'],best['lambda2']) < 0):
                raise ValueError('Invalid hyperparameter selection')
            required += [f"optuna/trial_{best['best_trial']:03d}/best_checkpoint.pt"]
        if step in ('test','validation'):
            relative = 'test/test.json' if step == 'test' else 'validation/final/validation.json'
            result = json.loads((self.path/relative).read_text())
            if result['samples'] <= 0 or not np.isfinite(result['cross_mean']):
                raise ValueError('Invalid final test evaluation')
        for name in required:
            path = self.path/name
            if path.suffix == '.pt':
                checkpoint = torch.load(path, map_location='cpu', weights_only=False)
                beta=checkpoint['model'].get('beta')
                if beta is not None and (not torch.isfinite(beta).all() or bool(beta<0)):
                    raise ValueError('Invalid saved beta')
                if not torch.isfinite(checkpoint['model']['a']).all():
                    raise ValueError('Nonfinite checkpoint parameters')
            elif path.suffix == '.npz':
                with np.load(path, allow_pickle=False) as data:
                    if not np.isfinite(data['a']).all() or not np.isfinite(data['slowness_s_per_km']).all():
                        raise ValueError('Nonfinite saved model')
        paths = {self.path/name for name in required}
        for directory in DIRECTORIES[step]:
            paths.update(p for p in (self.path/directory).rglob('*') if p.is_file())
        return {str(p.relative_to(self.path)): sha256(p) for p in sorted(paths)}

    def execute(self, step, *, rerun=False, runner=None, resume=False):
        if step not in STEPS:
            raise ValueError('Unknown stage')
        if step=='pilot' and not self.path.name.startswith(run_prefix(self.settings)):
            self.__dict__.update(TrainingRun(self.model_destination()).__dict__)
        if resume and (step != 'optuna' or rerun):
            raise ValueError('Resume is only supported for Optuna and cannot be combined with rerun')
        with self.lock():
            fresh = TrainingRun(self.path) # Always use the saved configuration, not stale GUI state.
            self.__dict__.update(fresh.__dict__)
            status = self.statuses()[step]
            if resume and status['valid']:
                return 'complete'  # Repeated Resume after completion is a no-op.
            if not status['runnable']:
                raise ValueError('Valid results from every prerequisite stage are required')
            previous = self.manifest['steps'].get(step, {})
            if resume and not self.can_resume():
                raise ValueError('No compatible stopped study to resume, or its data, configuration, code or results changed')
            if not resume and previous.get('status') not in (None, 'pending') and not rerun:
                raise ValueError('This stage has previous results; explicitly select rerun')
            context = self.context()
            if not resume:
                self._archive_from(step)
            self.manifest['steps'][step] = dict(status='running', context=context)
            if step == 'optuna':
                (self.path/STOP_FILE).unlink(missing_ok=True)
                self.manifest['steps'][step].update(stop_supported=True, resume_supported=True, execution_id=uuid.uuid4().hex)
            atomic_json(self.manifest_path, self.manifest)
            try:
                if runner is None:
                    from .workflow import run
                    runner = run
                runner(self.input_file, self.path, self.settings, self.velocity_config,
                       stage=WORKFLOW_STAGES[step], managed=True, **({'resume': True} if resume else {}))
                if step == 'optuna':
                    self._validation_outputs()
                files = self._validated_files(step)
                if context != self.context():
                    raise ValueError('Input or configuration changed while this stage was running')
                self.manifest['steps'][step] = dict(status='complete', context=context, files=files,
                                                   completed_at=datetime.now().astimezone().isoformat())
            except OptunaStopped as exc:
                files = {str(p.relative_to(self.path)): sha256(p)
                         for p in (self.path/'optuna').rglob('*') if p.is_file()}
                self.manifest['steps'][step] = dict(status='stopped', context=context, reason=str(exc),
                    stopped_at=datetime.now().astimezone().isoformat(), resume_files=files,
                    resume_supported=(self.path/'optuna/sampler.pkl').is_file()
                                     and (self.path/'optuna/study.sqlite3').is_file())
                return 'stopped'
            except BaseException as exc:
                self.manifest['steps'][step] = dict(status='failed', context=context, error=str(exc))
                raise
            finally:
                atomic_json(self.manifest_path, self.manifest)
