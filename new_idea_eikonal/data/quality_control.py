"""Data-only physical flags, never automatic pick rejection."""
import numpy as np

def audit_pairs(events, splits: dict, grid) -> dict:
    """Check every admitted pair with the new velocity-derived slowness bounds."""
    membership={eid:key for key in ('training','validation','test') for eid in splits[key]}
    report={key:dict(events=0,pairs=0,violations=0,by_station={},details=[]) for key in ('training','validation','test')}
    for e in events:
        r=report[membership[e.id]];r['events']+=1
        i,j=np.triu_indices(len(e.stations),1)
        bound=np.linalg.norm(e.receivers[i]-e.receivers[j],axis=1)*grid.maximum.max()
        excess=np.abs(e.observed[i]-e.observed[j])-bound
        r['pairs']+=len(i)
        for k in np.flatnonzero(excess>1e-9):
            r['violations']+=1
            for sid in (e.stations[i[k]],e.stations[j[k]]):r['by_station'][sid]=r['by_station'].get(sid,0)+1
            r['details'].append(dict(event=e.id,station1=e.stations[i[k]],station2=e.stations[j[k]],excess_s=float(excess[k])))
    return dict(datasets=report,policy='Report only; no pair or arrival rejected by this physical flag.',
                caveat='Continuous isotropic bound, not an exact bound on finite-grid artifacts. No identification of the faulty pick from a pair alone.')
