"""Run independent P-arrival-difference tomography from preprocessing HDF5.

PyCharm Run opens a preprocessing-folder picker and performs a read-only input
audit (outputs go in a new dedicated inversion run). Use --stage verify/all or
an explicit subsequent stage to advance. No FNN code is imported or modified.
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path
import sys

# Support PyCharm Run and direct execution from any working directory.
if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--preprocessing', type=Path, help='Folder containing boundaries.hd5, voxel_info.hd5 and config.yaml')
    parser.add_argument('--config', type=Path, help='Default: eikonal_inversion.yaml beside this script')
    parser.add_argument('--run-dir', type=Path, help='Resume this existing inversion directory; uses its saved YAML')
    parser.add_argument('--output-root', type=Path, help='Optional output parent; default: preprocessing/output')
    parser.add_argument('--stage', choices=['audit', 'verify', 'pilot', 'optuna', 'training', 'test', 'all'], default='audit')
    arguments = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
    if arguments.run_dir and not arguments.preprocessing:
        import json
        arguments.preprocessing = Path(json.loads((arguments.run_dir/'manifest.json').read_text())['preprocessing'])
    from eikonal_inversion.selection import select_preprocessing
    from eikonal_inversion.workflow import Run, Stopped
    run = None
    try:
        arguments.preprocessing = select_preprocessing(arguments.preprocessing)
        if arguments.preprocessing is None: return 0
        logging.info('Starting stage=%s; preprocessing=%s', arguments.stage, arguments.preprocessing)
        run = Run(arguments.preprocessing, arguments.config, arguments.run_dir, arguments.output_root)
        run.execute(arguments.stage)
        print(f'Run: {run.folder}')
        if arguments.stage == 'audit':
            print('Input audit complete. No real-data inversion was started.')
            print(f'Next: {sys.executable} {Path(__file__).resolve()} --run-dir "{run.folder}" --stage verify')
        return 0
    except (KeyboardInterrupt, Stopped):
        logging.warning('Stopped. Last accepted checkpoint and completed trials/stages preserved. Resume the same --run-dir.')
        return 130
    except Exception:
        logging.exception('Inversion stage failed; subsequent stages remain blocked.')
        return 1
    finally:
        if run: run.close()


if __name__ == '__main__':
    raise SystemExit(main())
