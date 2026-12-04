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
from pathlib import Path
import sys
import unittest
import yaml
import numpy as np
from .settings import load_config,config_id,DEFAULT_PATH
from .training.checkpoint import atomic_json,load,save
from .verification import numerical_checks,synthetic_check
from .data.loader import load_inputs
from .data.quality_control import audit_pairs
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

def checks(folder,config,method):
    """Automatic state tests plus configured numerical/synthetic gates."""
    from .tests import test_core
    text=io.StringIO();suite=unittest.defaultTestLoader.loadTestsFromModule(test_core)
    result=unittest.TextTestRunner(stream=text,verbosity=2).run(suite)
    (folder/'automated_tests.txt').write_text(text.getvalue())
    numerical=numerical_checks(config)
    case=folder/('synthetic_'+implementation_id()[:12]+'_'+config_id(config)[:12])
    synthetic=synthetic_check(config,method,case) if result.wasSuccessful() and numerical['passed'] else None
    report=dict(passed=bool(result.wasSuccessful() and numerical['passed'] and synthetic and synthetic['passed']),
                tests_run=result.testsRun,test_failures=len(result.failures),test_errors=len(result.errors),
                config_id=config_id(config),implementation_id=implementation_id(),method=method,
                numerical=numerical,synthetic=synthetic)
    atomic_json(folder/'verification.json',report)
    if not report['passed']:raise RuntimeError('Verification failed: real inversion blocked; see verification.json')
    return report

def require_gate(folder,config,method):
    path=folder/'verification.json'
    if not path.exists():raise RuntimeError('Run --stage verify in this --run-dir first')
    report=json.loads(path.read_text())
    if not report['passed'] or report['config_id']!=config_id(config) or report['implementation_id']!=implementation_id() or report['method']!=method:
        raise RuntimeError('Numerical verification is stale or failed; rerun --stage verify')

def input_identity(config):
    """Stream immutable input fingerprints; never copy raw preprocessing files."""
    digest=hashlib.sha256()
    for path in [Path(config['preprocessing'])/n for n in ('boundaries.hd5','voxel_info.hd5','config.yaml')]+[Path(config['splits_file'])]:
        digest.update(str(path.resolve()).encode())
        with path.open('rb') as stream:
            for block in iter(lambda:stream.read(1024**2),b''):digest.update(block)
    if config['station_weights_csv']:
        digest.update(Path(config['station_weights_csv']).read_bytes())
    return digest.hexdigest()

def main(method,argv=None):
    parser=argparse.ArgumentParser(description='Sequential common-spacetime Eikonal inversion: '+method)
    parser.add_argument('--config',type=Path,default=DEFAULT_PATH)
    parser.add_argument('--stage',choices=('verify','qc','pilot','train','test'),default='verify')
    parser.add_argument('--run-dir',type=Path,help='Resume exactly this existing output directory')
    args=parser.parse_args(argv);config=load_config(args.config)
    folder=args.run_dir or Path(config['output_root'])/(method.upper()+'_'+datetime.now().strftime('%Y-%m-%d_%H-%M-%S-%f'))
    folder=folder.resolve();folder.mkdir(parents=True,exist_ok=True)
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(levelname)s %(message)s',
        handlers=[logging.StreamHandler(),logging.FileHandler(folder/'run.log')])
    logging.info('run=%s method=%s stage=%s device=%s',folder,method,args.stage,config['device'])
    with run_lock(folder):
        copied=folder/'configuration.yaml'
        if copied.exists() and config_id(yaml.safe_load(copied.read_text()))!=config_id(config):
            raise ValueError('Run configuration changed; choose another run directory or original config')
        if not copied.exists():copied.write_text(yaml.safe_dump(config,sort_keys=False,allow_unicode=True))
        if args.stage=='verify':
            report=checks(folder,config,method)
            print(json.dumps(dict(output=str(folder),verification_passed=report['passed']),ensure_ascii=False));return 0
        if args.stage!='qc':require_gate(folder,config,method)
        grid,events,splits,audit=load_inputs(config)
        atomic_json(folder/'input_audit.json',audit)
        atomic_json(folder/'datasets.json',splits)
        qc=audit_pairs(events,splits,grid);atomic_json(folder/'quality_control.json',qc)
        for name,value in qc['datasets'].items():
            logging.warning('QC %s: %d pairs violate continuous physical bound; no automatic removal',name,value['violations'])
        if args.stage=='qc':print('QC reports:',folder);return 0
        effective=deepcopy(config)
        if args.stage=='pilot':
            effective['search']['trials']=config['training']['pilot_trials']
            effective['search']['startup_trials']=min(config['search']['startup_trials'],max(1,config['training']['pilot_trials']//2))
            effective['optimizer']['max_iterations']=config['training']['pilot_iterations']
        identity=input_identity(config)
        manifest=dict(method=method,protocol_id=config_id(effective),input_id=identity,
                      training_ids=splits['training'],validation_ids=splits['validation'],test_ids=splits['test'],
                      source='existing boundaries event.json cart/time',device=config['device'])
        destination=folder/('pilot' if args.stage=='pilot' else 'training');destination.mkdir(exist_ok=True)
        if (destination/'manifest.json').exists():
            if json.loads((destination/'manifest.json').read_text())!=manifest:raise RuntimeError('Input/configuration changed since checkpoint')
        else:atomic_json(destination/'manifest.json',manifest)
        (destination/'effective_configuration.yaml').write_text(yaml.safe_dump(effective,sort_keys=False))
        if args.stage=='train':
            pilot=folder/'pilot/final_metrics.json'
            if not pilot.exists():raise RuntimeError('A completed pilot is mandatory before full training')
            verification=json.loads((folder/'verification.json').read_text())
            if not verification['synthetic']['physical_model_recovery_demonstrated']:
                raise RuntimeError('Full run blocked: synthetic data loss decreased but recovery of the known slowness field was not demonstrated. Inspect reports and improve verification before a large run.')
        if args.stage in ('pilot','train'):
            train(destination,grid,events,splits,effective,method,pilot=args.stage=='pilot')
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
