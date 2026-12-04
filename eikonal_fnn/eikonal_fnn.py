"""Independent coordinate FNN + Eikonal P-arrival inversion; CPU or CUDA.

PyCharm Run selects a preprocessing directory and audits inputs. Explicit
--stage commands enable verification, training, optional Optuna and frozen test.
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
import sys

# Support PyCharm Run and direct execution from any working directory.
if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--preprocessing', type=Path)
    parser.add_argument('--config', type=Path, help='Default: eikonal_fnn.yaml beside this script')
    parser.add_argument('--baseline-run', type=Path, help='Direct Eikonal inversion run: reuse its physical configuration, splits and lambdas')
    parser.add_argument('--run-dir', type=Path, help='Resume the same FNN run')
    parser.add_argument('--output-root', type=Path)
    parser.add_argument('--stage', choices=['audit', 'verify', 'train', 'optuna', 'tuned-training', 'test', 'compare', 'all'], default='audit')
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
    if args.run_dir and not args.preprocessing:
        args.preprocessing = Path(json.loads((args.run_dir/'manifest.json').read_text())['preprocessing'])
    if args.baseline_run and not args.preprocessing:
        args.preprocessing = Path(json.loads((args.baseline_run/'manifest.json').read_text())['preprocessing'])
    from eikonal_inversion.selection import select_preprocessing
    from eikonal_fnn.workflow import Run, Stopped
    run = None
    try:
        args.preprocessing = select_preprocessing(args.preprocessing)
        if args.preprocessing is None: return 0
        logging.info('Starting FNN stage=%s; preprocessing=%s', args.stage, args.preprocessing)
        run = Run(args.preprocessing, args.config, args.run_dir, args.baseline_run, args.output_root)
        run.execute(args.stage)
        print(f'FNN run: {run.folder}')
        if args.stage == 'audit':
            print('No training started. Next:')
            print(f'{sys.executable} {Path(__file__).resolve()} --run-dir "{run.folder}" --stage verify')
        return 0
    except (KeyboardInterrupt, Stopped):
        logging.warning('Stopped; resume the same --run-dir. Model, Adam state and completed trials are preserved.')
        return 130
    except Exception:
        logging.exception('FNN stage failed; subsequent stages remain blocked.')
        return 1
    finally:
        if run: run.close()


if __name__ == '__main__': raise SystemExit(main())
