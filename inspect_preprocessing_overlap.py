"""Read-only overlap audit and nested training cohorts from preprocessing HDF5.

Archived memberships are a geometry selection aid, never arrival acceptance
criteria or substitutes for new curved Eikonal rays. No input file is written.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
import hashlib
import json

import h5py
import numpy as np
from eikonal_inversion.data import document

DEFAULT = Path('/media/iarv/Samsung/Events/2026_11_25_17_54_43')


def memberships(folder: Path) -> tuple[dict, dict]:
    """Use each current logical record once, without scanning HDF5 indexes."""
    result = {}; audit = {}
    with h5py.File(folder/'active_common_and_unique_voxels.hd5', 'r') as h:
        g = h['collections/active_common_and_unique_voxels']
        for kind in ('common', 'unique'):
            md = document(g['records/metadata/'+kind+'_voxels.json'])
            docs = [document(x) for x in g['records/'+kind].values()]
            docs = [d for d in docs if d['generation'] == md['generation']]
            audit[kind] = dict(generation=md['generation'], records=len(docs))
            for d in docs:
                item = d['data']['value']['item']; cell = item['voxel']
                if cell in result:
                    raise ValueError(f'Duplicate logical voxel: {cell}')
                if kind == 'common':
                    rays = {(r['event'], r['station']) for ch in item['channels'] for r in ch['rays']}
                else:
                    rays = {(item['event'], item['station'])}
                result[cell] = rays
        active = document(g['records/metadata/active_voxels.json'])
        audit['active_header'] = active['header']
        if len(result) != active['header']['nof_voxels']:
            raise ValueError('Voxel totals conflict with current metadata')
        rays = set.union(*result.values())
        if len(rays) != active['header']['nof_event_station_pairs_with_voxels']:
            raise ValueError('Ray totals conflict with current metadata')
        audit['metric_versions'] = [dict(generation=(d:=document(x))['generation'],
            source_path=d.get('source_path'), counts={k:v for k,v in d['header'].items() if k.startswith('nof_')})
            for x in g['metrics'].values()]
    return result, audit


def rank_training(folder: Path, count: int = 100) -> tuple[list[str], dict, dict]:
    """Overlap-only deterministic greedy order; all selected IDs are training."""
    voxel_rays, audit = memberships(folder)
    with h5py.File(folder/'verification.hd5', 'r') as h:
        g=h['dataset_split']
        if g.attrs['pair_fingerprint'] != h['arrival_compatibility'].attrs['fingerprint']:
            raise ValueError('Published splits do not match current arrival membership')
        splits = {k:set(g[n].asstr()[:].tolist()) for k,n in
                  (('training','training'),('validation','verification'),('test','test'))}
    event_cells=defaultdict(set)
    for cell,rays in voxel_rays.items():
        for eid,_ in rays:
            event_cells[eid].add(cell)
    ids=sorted(set(event_cells)&splits['training']); cells=sorted(voxel_rays)
    if len(ids)<count:
        raise ValueError('Too few eligible training geometries')
    ci={c:j for j,c in enumerate(cells)}
    matrix=np.zeros((len(ids),len(cells)),dtype=np.int32)
    for i,eid in enumerate(ids):
        matrix[i,[ci[c] for c in event_cells[eid]]]=1
    overlap=matrix@matrix.T; np.fill_diagonal(overlap,-1)
    seed=np.unravel_index(np.argmax(overlap),overlap.shape)
    chosen=list(seed); remaining=set(range(len(ids)))-set(chosen)
    while len(chosen)<count:
        counts=matrix[chosen].sum(0)
        # Primary score rewards independent event intersections, not station counts.
        k=max(remaining,key=lambda i:(int(matrix[i]@counts),int(matrix[i].sum()),-i))
        chosen.append(k);remaining.remove(k)
    selected=[ids[i] for i in chosen]
    assert not set(selected)&(splits['validation']|splits['test'])
    audit.update(active_voxels=len(cells),common_between_distinct_events=sum(
        len({e for e,_ in r})>1 for r in voxel_rays.values()),
        events=len(event_cells),distinct_rays=len(set.union(*voxel_rays.values())),
        split_counts={k:len(v) for k,v in splits.items()},
        eligible_training=len(ids),selection='greedy sum of pairwise voxel intersections; deterministic ID tie break',
        caveat='Historical HHL accepted-ray subset; geometric shortlist only. Recompute new Eikonal rays and use reliable P geometry.',
        seed_pair=dict(events=selected[:2],shared_voxels=int(overlap[seed]),
                       individual_voxels=[len(event_cells[e]) for e in selected[:2]]),
        top_voxels=[dict(voxel=c,rays=len(r),events=len({e for e,_ in r}))
                    for c,r in sorted(voxel_rays.items(),key=lambda x:-len({e for e,_ in x[1]}))[:20]])
    prefixes={}
    for n in (2,5,10,20,50,100):
        if n>len(chosen):continue
        counts=matrix[chosen[:n]].sum(0)
        o=overlap[np.ix_(chosen[:n],chosen[:n])]
        prefixes[str(n)]=dict(events=selected[:n],union_voxels=int((counts>0).sum()),
            shared_voxels=int((counts>1).sum()),max_events_per_voxel=int(counts.max()),
            mean_pairwise_intersection=float(o[np.triu_indices(n,1)].mean()),
            events_per_voxel={c:int(v) for c,v in zip(cells,counts) if v})
    audit['prefixes']=prefixes
    return selected,audit,{e:sorted(event_cells[e]) for e in selected}


def main() -> None:
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--preprocessing',type=Path,default=DEFAULT)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args();selected,audit,event_cells=rank_training(args.preprocessing)
    args.output.mkdir(parents=True,exist_ok=True)
    audit['selected_events']=selected;audit['event_voxels']=event_cells
    audit['source_sha256']=hashlib.sha256((args.preprocessing/'active_common_and_unique_voxels.hd5').read_bytes()).hexdigest()
    (args.output/'preprocessing_overlap.json').write_text(json.dumps(audit,indent=2))
    (args.output/'training_event_order.txt').write_text('\n'.join(selected)+'\n')
    print(json.dumps({k:v for k,v in audit.items() if k not in ('prefixes','event_voxels','selected_events','metric_versions')},indent=2))


if __name__=='__main__':
    main()
