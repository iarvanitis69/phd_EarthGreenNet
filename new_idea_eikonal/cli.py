"""Shared executable workflow; default verifies, never starts a large inversion."""
from __future__ import annotations
import argparse
from contextlib import contextmanager
from copy import deepcopy
from datetime import datetime
import fcntl
import hashlib
import io
import json
import logging
import re
from pathlib import Path
from zoneinfo import ZoneInfo
import unittest
import yaml
import numpy as np
from .settings import load_config,config_id,DEFAULT_PATH
from .training.checkpoint import atomic_json,load,save
from .verification import numerical_checks,synthetic_check
from .data.loader import load_inputs
from .training.epoch_loop import train,decode
from .evaluation.metrics import evaluate
from .forward.eikonal import Forward

def implementation_id():
    """Numerical gate expires when the independent code or reused solver changes."""
    root=Path(__file__).parent;digest=hashlib.sha256()
    paths=sorted(root.rglob('*.py'))+[root.parent/'eikonal_inversion/solver.py',root.parent/'eikonal_inversion/cuda_solver.py']
    for path in paths:
        if 'outputs' in path.relative_to(root.parent).parts:continue
        digest.update(str(path.relative_to(root.parent)).encode());digest.update(path.read_bytes())
    return digest.hexdigest()

@contextmanager
def run_lock(folder):
    """Exclusive lock for this NEW run only; never stop or change an older run."""
    with (folder/'.lock').open('a+') as handle:
        try:fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise RuntimeError('This new_idea_eikonal run is already active') from None
        try:yield
        finally:fcntl.flock(handle,fcntl.LOCK_UN)

@contextmanager
def session_folder(output_root, finish, verify_config=None, verify_method=None, *, method=None):
    """Create timestamp_METHOD sessions; also accept existing timestamp-only names."""
    selected_method=method or verify_method
    if selected_method not in ('lsqr','lbfgsb'):
        raise ValueError('Session method must be lsqr or lbfgsb')
    suffix=selected_method.upper()
    root = Path(output_root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    pointer = root / 'session_info.txt'
    with (root / 'session_info.txt.lock').open('a+') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError(f'An inversion stage is already active under {root}') from None

        name = pointer.read_text(encoding='utf-8').strip() if pointer.exists() else ''
        if name:
            match=re.fullmatch(r'[0-9]{4}(?:_[0-9]{2}){5}(?:_[0-9]{6})?(?:_(LSQR|LBFGSB))?', name)
            if not match:
                raise ValueError(f'Invalid run timestamp in {pointer}')
            folder = root / name
            if not folder.is_dir():
                if folder.exists():
                    raise ValueError(f'Active inversion path is not a directory: {folder}')
                if verify_method is None:
                    raise FileNotFoundError(f'Active inversion folder does not exist: {folder}; '
                                            'use --stage verify to start a new session')
                logging.getLogger(__name__).warning('Previous session folder is missing: %s; creating a new %s verification session',
                                                    folder,suffix)
                name=''
            if match.group(1) is not None and match.group(1)!=suffix:
                if verify_method is None:
                    raise ValueError(f'Active session belongs to {match.group(1)}; start --stage verify for {suffix}')
                name=''
            snapshot = folder / 'configuration.yaml'
            if verify_config is not None and snapshot.exists():
                if config_id(yaml.safe_load(snapshot.read_text())) != config_id(verify_config):
                    name = ''
            report = folder / 'verification.json'
            if verify_method is not None and report.exists():
                if json.loads(report.read_text())['method'] != verify_method:
                    name = ''
        if not name:
            now = datetime.now(ZoneInfo('Europe/Athens'))
            folder = root / (now.strftime('%Y_%m_%d_%H_%M_%S')+'_'+suffix)
            try:
                folder.mkdir()
            except FileExistsError:
                folder = root / (now.strftime('%Y_%m_%d_%H_%M_%S_%f')+'_'+suffix)
                folder.mkdir()
            temporary = pointer.with_suffix('.tmp')
            temporary.write_text(folder.name, encoding='utf-8')
            temporary.replace(pointer)

        yield folder
        if finish:
            pointer.unlink()


def checks(folder,config,method):
    """Automatic state tests plus configured numerical/synthetic gates."""
    from .tests import test_core,test_single_event_selection,test_grid_reader,test_verification_policy,test_trial_stopping
    text=io.StringIO();suite=unittest.defaultTestLoader.loadTestsFromModule(test_core)
    suite.addTests(unittest.defaultTestLoader.loadTestsFromModule(test_single_event_selection))
    suite.addTests(unittest.defaultTestLoader.loadTestsFromModule(test_grid_reader))
    suite.addTests(unittest.defaultTestLoader.loadTestsFromModule(test_verification_policy))
    suite.addTests(unittest.defaultTestLoader.loadTestsFromModule(test_trial_stopping))
    from .tests import test_gpu_backend
    suite.addTests(unittest.defaultTestLoader.loadTestsFromTestCase(test_gpu_backend.DeviceOperatorTests))
    suite.addTests(unittest.defaultTestLoader.loadTestsFromTestCase(test_gpu_backend.ForwardIntegrationTests))
    gpu_revision=None
    if config['device']=='gpu':
        from .forward.gpu_backend import BACKEND_REVISION
        gpu_revision=BACKEND_REVISION
        suite.addTests(unittest.defaultTestLoader.loadTestsFromTestCase(test_gpu_backend.CUDAOperatorTests))
    result=unittest.TextTestRunner(stream=text,verbosity=2).run(suite)
    (folder/'automated_tests.txt').write_text(text.getvalue())
    numerical=numerical_checks(config)
    grid_id=grid_identity(config)
    case=folder/('synthetic_'+implementation_id()[:12]+'_'+config_id(config)[:12]+'_'+grid_id[:12])
    synthetic=synthetic_check(config,method,case) if result.wasSuccessful() and numerical['passed'] else None
    report=dict(passed=bool(result.wasSuccessful() and numerical['passed'] and synthetic and synthetic['passed']),
                tests_run=result.testsRun,test_failures=len(result.failures),test_errors=len(result.errors),
                config_id=config_id(config),implementation_id=implementation_id(),method=method,
                gpu_backend_revision=gpu_revision,
                grid_id=grid_id,numerical=numerical,synthetic=synthetic)
    atomic_json(folder/'verification.json',report)
    if not report['passed']:raise RuntimeError('Verification failed: real inversion blocked; see verification.json')
    return report

def require_gate(folder,config,method):
    path=folder/'verification.json'
    if not path.exists():raise RuntimeError('Run --stage verify for this session first')
    report=json.loads(path.read_text())
    if not report['passed'] or report['config_id']!=config_id(config) or report['implementation_id']!=implementation_id() or report['method']!=method:
        raise RuntimeError('Numerical verification is stale or failed; rerun --stage verify')
    if config['device']=='gpu':
        from .forward.gpu_backend import BACKEND_REVISION
        if report.get('gpu_backend_revision')!=BACKEND_REVISION:
            raise RuntimeError('GPU backend changed; rerun --stage verify before inversion')
    if report.get('grid_id') != grid_identity(config):
        raise RuntimeError('Preprocessing grid changed; rerun --stage verify')

def file_digest(paths):
    digest=hashlib.sha256()
    for path in paths:
        digest.update(str(path.resolve()).encode())
        with path.open('rb') as stream:
            for block in iter(lambda:stream.read(1024**2),b''):digest.update(block)
    return digest

def grid_identity(config):
    folder=Path(config['preprocessing'])
    return file_digest((folder/'voxel_info.hd5', folder/'config.yaml')).hexdigest()

def input_identity(config):
    """Stream immutable input fingerprints; never copy raw preprocessing files."""
    folder=Path(config['preprocessing'])
    paths=[folder/n for n in ('boundaries.hd5','verification.hd5','voxel_info.hd5','config.yaml')]
    digest=file_digest([*paths,Path(config['splits_file'])])
    if config['station_weights_csv']:
        digest.update(Path(config['station_weights_csv']).read_bytes())
    return digest.hexdigest()

def main(method,argv=None):
    parser=argparse.ArgumentParser(description='Sequential common-spacetime Eikonal inversion: '+method)
    parser.add_argument('--config',type=Path,default=DEFAULT_PATH)
    parser.add_argument('--stage',choices=('verify','pilot','train','test'),default='verify')
    parser.add_argument('--run-dir',type=Path,help='Resume exactly this existing output directory')
    parser.add_argument('--finish-session', action='store_true',
                        help='Clear the active session after this stage succeeds')
    args=parser.parse_args(argv);config=load_config(args.config)
    if args.run_dir is not None:
        if args.finish_session:
            parser.error('--finish-session applies to automatic sessions only')
        folder=args.run_dir.resolve()
        folder.mkdir(parents=True,exist_ok=True)
        return run_stage(folder, config, method, args.stage)

    verify_config = config if args.stage == 'verify' else None
    with session_folder(config['output_root'], args.finish_session or args.stage == 'test',
                        verify_config=verify_config,
                        verify_method=method if args.stage == 'verify' else None,method=method) as folder:
        return run_stage(folder, config, method, args.stage)


def run_stage(folder, config, method, stage):
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(levelname)s %(message)s',
        handlers=[logging.StreamHandler(),logging.FileHandler(folder/'run.log')])
    logging.info('run=%s method=%s stage=%s device=%s',folder,method,stage,config['device'])
    with run_lock(folder):
        copied=folder/'configuration.yaml'
        if copied.exists() and config_id(yaml.safe_load(copied.read_text()))!=config_id(config):
            raise ValueError('Run configuration changed; choose another run directory or original config')
        if not copied.exists():copied.write_text(yaml.safe_dump(config,sort_keys=False,allow_unicode=True))
        if stage=='verify':
            saved_verification = folder / 'verification.json'
            if saved_verification.exists() and json.loads(saved_verification.read_text())['method'] != method:
                raise ValueError('This run already belongs to a different inversion algorithm')
            report=checks(folder,config,method)
            result=report['synthetic']
            print(json.dumps(dict(output=str(folder), verification_passed=report['passed'],
                                  recorded_hypothesis=result['recorded_hypothesis'],
                                  selected_hypothesis=result['selected_hypothesis']),
                             ensure_ascii=False, indent=2))
            return 0
        require_gate(folder,config,method)
        grid,events,splits,audit=load_inputs(config)
        atomic_json(folder/'input_audit.json',audit)
        atomic_json(folder/'datasets.json',splits)
        effective=deepcopy(config)
        if stage=='pilot':
            if 'pilot_trials' in config['training']:
                budget=config['training']['pilot_trials']
                effective['search']['trials']=budget
                effective['search']['startup_trials']=min(config['search']['startup_trials'],max(1,budget//2))
            effective['optimizer']['max_iterations']=config['training']['pilot_iterations']
        identity=input_identity(config)
        manifest=dict(method=method,protocol_id=config_id(effective),input_id=identity,
                      training_ids=splits['training'],validation_ids=splits['validation'],test_ids=splits['test'],
                      source='existing boundaries event.json cart/time',device=config['device'])
        destination=folder/('pilot' if stage=='pilot' else 'training');destination.mkdir(exist_ok=True)
        if (destination/'manifest.json').exists():
            if json.loads((destination/'manifest.json').read_text())!=manifest:raise RuntimeError('Input/configuration changed since checkpoint')
        else:atomic_json(destination/'manifest.json',manifest)
        (destination/'effective_configuration.yaml').write_text(yaml.safe_dump(effective,sort_keys=False))
        if stage=='train':
            pilot=folder/'pilot/final_metrics.json'
            if not pilot.exists():raise RuntimeError('A completed pilot is mandatory before full training')
        if stage in ('pilot','train'):
            train(destination,grid,events,splits,effective,method,pilot=stage=='pilot')
            print('Completed:',destination);return 0
        checkpoint=folder/'training/checkpoint.npz'
        if not checkpoint.exists():raise RuntimeError('Final training must finish before test')
        _,state=load(checkpoint)
        if state['epoch']!=config['training']['epochs'] or state['event_index']!=0:raise RuntimeError('Training is incomplete')
        a,state=load(folder/'training/best_validation.npz')
        forward=Forward(grid,config);by_id={e.id:e for e in events}
        metrics=evaluate(forward,a,[by_id[eid] for eid in splits['test']],{},config)
        atomic_json(folder/'test_metrics.json',metrics)
        print('Frozen-field test RMSE:',metrics['RMSE_s']);return 0

def entry(method):
    try:raise SystemExit(main(method))
    except (ValueError,RuntimeError,FileNotFoundError,MemoryError) as error:
        logging.error('%s',error);raise SystemExit(2)
