"""Verification_2: full L-BFGS-B station-count study and final report.html."""
from __future__ import annotations

if __package__ in (None,''):
    import sys
    from pathlib import Path
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
from datetime import datetime
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import shutil
import sys
import time

import yaml

from Verification_1.geometry import sha256
from Verification_2.data import load_known,make_cases,make_initializations,save_design
from Verification_2.backend import library
from Verification_2.workflow import initialize,process_case,atomic_json
from Verification_2.reporting import report,write_csv,flatten

ROOT=Path(__file__).resolve().parent


def numerical_hash()->str:
    """Prevent a resumed numeric experiment from mixing different algorithms."""
    digest=hashlib.sha256()
    for name in ('math.cpp','backend.py','data.py','optimizer.py','diagnostics.py','workflow.py'):
        digest.update(name.encode());digest.update((ROOT/name).read_bytes())
    return digest.hexdigest()


def verification_1_fingerprints()->dict:
    """Only read the earlier implementation; exclude generated caches/results."""
    source=ROOT.parent/'Verification_1'
    return {str(p.relative_to(source)):sha256(p) for p in sorted(source.rglob('*'))
            if p.is_file() and p.suffix in ('.py','.yaml','.md','.txt')
            and 'results' not in p.parts and '__pycache__' not in p.parts}


def run(folder:Path,config:dict,*,prepare_only=False,report_only=False)->dict:
    import fcntl
    folder.mkdir(parents=True,exist_ok=True)
    with (folder/'.lock').open('a') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError as exc:raise RuntimeError('This Verification_2 run is already active') from exc
        return _locked(folder,config,prepare_only=prepare_only,report_only=report_only)


def _locked(folder:Path,config:dict,*,prepare_only=False,report_only=False)->dict:
    start=time.perf_counter()
    if config['starts']<20 or config['noise_ms']!=[0,10,20,50,100]:
        raise ValueError('Require >=20 starts and the same five noise levels')
    source=(ROOT.parent/config['source_run']).resolve();known=load_known(source)
    if known.initial.shape!=(100,4) or known.stations.shape!=(10,3):
        raise ValueError('The source must contain the same 100 events and ten available stations')
    cases=make_cases(known,config);fingerprints=verification_1_fingerprints()
    identity=hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()
    manifest=dict(config_id=identity,numerical_code_id=numerical_hash(),source_input_sha256=known.input_sha256,
                  verification_1_source_fingerprints=fingerprints)
    path=folder/'manifest.json'
    if path.exists():
        if json.loads(path.read_text())!=manifest:raise ValueError('Configuration, source data or numerical implementation changed')
    else:
        atomic_json(path,manifest);(folder/'configuration.yaml').write_text(yaml.safe_dump(config,sort_keys=False))
        shutil.copyfile(source/'synthetic_inputs.hd5',folder/'synthetic_inputs.hd5')
        snapshot=folder/'source_snapshot';snapshot.mkdir()
        for p in ROOT.iterdir():
            if p.suffix in ('.py','.cpp','.yaml'):shutil.copyfile(p,snapshot/p.name)
    if sha256(folder/'synthetic_inputs.hd5')!=known.input_sha256:raise ValueError('Observation copy differs from Verification_1')
    if not (folder/'design.hd5').exists():
        initializations,physical=make_initializations(known,config)
        save_design(folder/'design.hd5',known,cases,initializations,physical,config)
    library()
    planned=len(cases)*len(config['noise_ms'])
    atomic_json(folder/'design.json',dict(cases=len(cases),noise_levels=config['noise_ms'],case_noise_combinations=planned,
        starts_each=config['starts'],joint_inversions=planned*config['starts'],unknowns=401,
        bounds='exact stored Verification_1 full-network spheres/time windows; never recalculated for fewer stations',
        geometry=known.grid.audit,case_ids=[c['id'] for c in cases],
        no_optuna_imported='optuna' not in sys.modules))
    if prepare_only:return dict(status='prepared',planned_cases=planned)
    summaries=[]
    if report_only:
        summaries=[json.loads(p.read_text()) for p in folder.glob('*/noise_*/summary.json')]
    else:
        atomic_json(folder/'status.json',dict(status='running',completed_cases=0,planned_cases=planned,planned_joint_inversions=planned*config['starts']))
        with ProcessPoolExecutor(max_workers=config['workers'],mp_context=multiprocessing.get_context('spawn'),
                                 initializer=initialize,initargs=(config,str(folder),str(source))) as pool:
            futures=[pool.submit(process_case,case,noise) for case in cases for noise in config['noise_ms']]
            for future in as_completed(futures):
                result=future.result();summaries.append(result)
                atomic_json(folder/'status.json',dict(status='running',completed_cases=len(summaries),planned_cases=planned,
                    completed_joint_inversions=sum(r['starts'] for r in summaries),planned_joint_inversions=planned*config['starts'],
                    last_case=result['case'],last_noise_ms=result['noise_ms']))
                write_csv(folder/'summary.csv',[flatten(r) for r in summaries])
    complete=len(summaries)==planned
    report(folder,config,summaries,complete=complete)
    unchanged=verification_1_fingerprints()==fingerprints
    if not unchanged:raise RuntimeError('Verification_1 sources changed during this study')
    if sha256(source/'synthetic_inputs.hd5')!=known.input_sha256:raise RuntimeError('Verification_1 inputs changed during this study')
    previous=json.loads((folder/'verification.json').read_text()) if report_only and (folder/'verification.json').exists() else None
    verification=dict(passed=complete,all_cases_complete=complete,cases=len(summaries),joint_inversions=sum(r['starts'] for r in summaries),
                      profiles=sum(r['profile_points'] for r in summaries),unknowns=401,
                      verification_1_unchanged=unchanged,source_inputs_byte_identical=True,
                      analytic_gradients=True,adjoint_used=False,optuna_used=False,
                      optuna_imported='optuna' in sys.modules,regularization_used=False,
                      independent_voxel_parameters=0,wall_s=time.perf_counter()-start)
    if previous:
        verification['report_regeneration_wall_s']=verification['wall_s'];verification['wall_s']=previous['wall_s']
    atomic_json(folder/'verification.json',verification)
    atomic_json(folder/'status.json',dict(status='complete' if complete else 'partial_report',**verification))
    print('VERIFICATION_2_COMPLETE '+json.dumps(dict(report=str(folder/'report.html'),**verification)),flush=True)
    return verification


def main(argv=None)->int:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,default=ROOT/'config.yaml')
    parser.add_argument('--output',type=Path)
    parser.add_argument('--resume',type=Path)
    parser.add_argument('--prepare-only',action='store_true')
    parser.add_argument('--report-only',action='store_true')
    args=parser.parse_args(argv)
    try:
        for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
        os.environ.setdefault('MPLCONFIGDIR','/tmp/earthgreen_verification_2_matplotlib')
        folder=(args.resume or args.output or ROOT/'results'/datetime.now().strftime('%Y_%m_%d_%H_%M_%S')).resolve()
        if folder.exists() and not args.resume:raise FileExistsError('Directory exists; use --resume')
        config=yaml.safe_load((folder/'configuration.yaml' if args.resume else args.config).read_text())
        run(folder,config,prepare_only=args.prepare_only,report_only=args.report_only)
        return 0
    except KeyboardInterrupt:
        print('Stopped. Atomic completed starts/profile points retained; resume with --resume RUN.',flush=True)
        return 130
    except Exception:
        import traceback
        traceback.print_exc();return 1


if __name__=='__main__':sys.exit(main())
