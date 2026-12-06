"""Restore a completed event iteration into a NEW run directory; never overwrite."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import h5py


def restore_fork(run: Path,iteration: int,output: Path) -> Path:
    source=run/'iterations'/f'iteration_{iteration:06d}.hd5'
    if output.exists():raise FileExistsError('Choose a new empty run path: '+str(output))
    with h5py.File(source,'r') as h:
        if not h.attrs.get('complete_external_iteration'):raise ValueError('Snapshot is incomplete')
        config=h.attrs['configuration_yaml'];meta=json.loads(h.attrs['metadata'])
        if len(meta['history'])!=iteration:raise ValueError('Snapshot iteration metadata differs')
    output.mkdir(parents=True)
    shutil.copyfile(source,output/'checkpoint.hd5')
    with h5py.File(source,'r') as h:
        if 'synthetic_inputs' in h:
            with h5py.File(output/'synthetic_inputs.hd5','w') as dest:
                for key in h['synthetic_inputs']:h.copy(h['synthetic_inputs/'+key],dest,name=key)
        else:shutil.copyfile(run/'synthetic_inputs.hd5',output/'synthetic_inputs.hd5')
        for key in ('dataset_audit','origin_consistency_audit'):
            if key+'_json' in h.attrs:(output/(key+'.json')).write_text(h.attrs[key+'_json'])
            elif (run/(key+'.json')).exists():shutil.copyfile(run/(key+'.json'),output/(key+'.json'))
    (output/'configuration.yaml').write_text(config)
    target=output/'iterations';target.mkdir()
    index=json.loads((run/'iterations/index.json').read_text())
    index['iterations']=[r for r in index['iterations'] if r['iteration']<=iteration]
    for record in index['iterations']:
        old=run/'iterations'/record['file'];new=target/record['file']
        try:os.link(old,new)
        except OSError:shutil.copyfile(old,new)
    (target/'index.json').write_text(json.dumps(index,indent=2))
    (target/'latest.json').write_text(json.dumps(index['iterations'][-1],indent=2))
    (output/'restoration.json').write_text(json.dumps(dict(source=str(source.resolve()),iteration=iteration,
        automatic_inversion_started=False,original_run_unchanged=True),indent=2))
    return output/'checkpoint.hd5'


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path,required=True)
    p.add_argument('--iteration',type=int,required=True);p.add_argument('--output',type=Path,required=True)
    args=p.parse_args();print(restore_fork(args.run.resolve(),args.iteration,args.output.resolve()))
