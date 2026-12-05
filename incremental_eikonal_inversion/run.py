"""Direct PyCharm/terminal launcher; default action is synthetic verification."""
from __future__ import annotations

if __package__ in (None, ''):
    import sys
    from pathlib import Path
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

import argparse
from contextlib import contextmanager
from datetime import datetime
import fcntl
import json
import logging
from pathlib import Path
import resource
import shutil
import sys
import yaml
from incremental_eikonal_inversion.settings import load_config, DEFAULT_CONFIG
from incremental_eikonal_inversion.storage import create_run, load


@contextmanager
def run_lock(folder: Path):
    """Two processes cannot commit to the same run concurrently."""
    with (folder/'.lock').open('a') as stream:
        try:
            fcntl.flock(stream,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f'Another process is using {folder}') from exc
        try:
            yield
        finally:
            fcntl.flock(stream,fcntl.LOCK_UN)


def main(argv=None) -> int:
    parser=argparse.ArgumentParser(description='P-arrival incremental Eikonal research implementation; no neural network.')
    parser.add_argument('--config',type=Path,default=DEFAULT_CONFIG)
    parser.add_argument('--run-dir',type=Path,help='Existing INCREMENTAL run; required after verification')
    parser.add_argument('--stage',choices=('verify','inspect','pilot','train','validation','test'),default='verify')
    args=parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(levelname)s %(message)s',force=True)
    try:
        config=load_config(args.config)
        if args.run_dir is None and args.stage not in ('verify','inspect'):
            raise ValueError('Specify --run-dir pointing to a verified run; no new run is created for continuation')
        folder=args.run_dir.resolve() if args.run_dir else create_run(config)
        if not folder.is_dir():
            raise FileNotFoundError(f'Run folder does not exist: {folder}')
        with run_lock(folder):
            snapshot=folder/'configuration.yaml'
            if snapshot.exists():
                previous=yaml.safe_load(snapshot.read_text())
                if previous.get('config_id')!=config['config_id']:
                    raise ValueError('This run uses a different saved configuration')
            else:
                snapshot.write_text(yaml.safe_dump(config,sort_keys=False,allow_unicode=True))
            fh=logging.FileHandler(folder/'execution.log',encoding='utf-8');fh.setFormatter(logging.Formatter('%(asctime)s %(levelname)s %(message)s'))
            logging.getLogger().addHandler(fh)
            logging.info('run=%s stage=%s device=cpu config_id=%s',folder,args.stage,config['config_id'])
            if args.stage=='verify':
                from incremental_eikonal_inversion.verification import verify
                attempt=folder/'synthetic_tests'/'attempts'/datetime.now().strftime('%Y_%m_%d_%H_%M_%S_%f')
                result=verify(config,attempt)
                shutil.copyfile(attempt/'verification.json',folder/'synthetic_tests/verification.json')
                logging.info('verification_passed=%s report=%s',result['passed'],attempt/'verification.json')
                return 0 if result['passed'] else 2
            from incremental_eikonal_inversion.data import load_data
            from incremental_eikonal_inversion.eikonal import Eikonal
            from incremental_eikonal_inversion.verification import require_verified
            if args.stage!='inspect':
                require_verified(folder,config)
            grid,events,splits,audit=load_data(config)
            (folder/'input_audit.json').write_text(json.dumps(audit,indent=2))
            if not (folder/'preprocessing_configuration.yaml').exists():
                shutil.copyfile(Path(config['preprocessing'])/'config.yaml',folder/'preprocessing_configuration.yaml')
            logging.info('grid=%s events=%d splits=%s',grid.shape,len(events),{k:len(v) for k,v in splits.items()})
            if args.stage=='inspect':
                return 0
            solver=Eikonal(grid,config['solver'])
            if args.stage in ('pilot','train'):
                from incremental_eikonal_inversion.workflow import run
                if args.stage=='train':
                    path=folder/'pilot/checkpoint.hd5'
                    if not path.exists():
                        raise RuntimeError('Complete --stage pilot first')
                    _,meta=load(path,grid,config)
                    if meta['status']!='complete':
                        raise RuntimeError('Pilot is incomplete; full training remains blocked')
                result=run(folder,grid,events,splits,solver,config,pilot=args.stage=='pilot')
            else:
                from incremental_eikonal_inversion.evaluation import evaluate
                path=folder/'training/checkpoint.hd5'
                if not path.exists():
                    raise RuntimeError('Complete --stage train first')
                state,meta=load(path,grid,config,solver)
                if meta['status']!='complete':
                    raise RuntimeError('Final model is not complete; held-out evaluation blocked')
                selected=[e for e in events if e.id in splits[args.stage]]
                result=evaluate(state,selected,solver,config,folder/args.stage,relocate=True)
            (folder/f'{args.stage}_summary.json').write_text(json.dumps(result,indent=2))
            logging.info('stage=%s complete; peak_ram_mb=%.1f',args.stage,resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
            return 0 if result.get('status','complete')=='complete' else 3
    except KeyboardInterrupt:
        logging.warning('Stopped; committed state and pending queue are saved. Repeat the same command to resume.')
        return 130
    except Exception:
        logging.exception('Stage failed. Real-data stages remain gated; previous implementations are unchanged.')
        return 1


if __name__=='__main__':
    sys.exit(main())
