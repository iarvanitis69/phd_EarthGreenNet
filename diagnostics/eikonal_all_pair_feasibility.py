"""Read-only all-event P-pair audit, without forward solves or optimization.

Test picks are inspected only for this explicitly requested data-quality audit;
no test-based parameter selection or test model evaluation is performed.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import html
import json
import logging
import math
import os
from pathlib import Path
import sys

os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import h5py
import numpy as np
from diagnostics.eikonal_arrival_diagnostics import choose_trial, grid_from_result, write_csv, write_json, idle_guard, travel_times
from eikonal_inversion.data import read_arrivals


def loss_partition(residuals: list[np.ndarray], masks: list[np.ndarray], weighting: str) -> dict:
    """Decompose the original MSE; separately renormalize retained observations.

    Under equal-event weighting, events with no retained pair are excluded from
    the filtered mean, never silently assigned a zero residual.
    """
    if not residuals or len(residuals) != len(masks):
        raise ValueError('Require matching nonempty event residuals and masks.')
    if weighting not in ('events', 'pairs'):
        raise ValueError('Unknown arrival weighting.')
    squares = [np.asarray(r, dtype=float)**2 for r in residuals]
    masks = [np.asarray(m, dtype=bool) for m in masks]
    if any(s.shape != m.shape or not len(s) for s, m in zip(squares, masks)):
        raise ValueError('Residual and mask shapes differ or contain an empty event.')
    total_pairs = sum(map(len, squares))
    weights = [1/(len(squares)*len(s)) if weighting == 'events' else 1/total_pairs for s in squares]
    total = sum(float(s.sum())*w for s, w in zip(squares, weights))
    bad = sum(float(s[m].sum())*w for s, m, w in zip(squares, masks, weights))
    remaining = [s[~m] for s, m in zip(squares, masks) if (~m).any()]
    filtered = ((float(np.mean([s.mean() for s in remaining])) if weighting == 'events'
                 else float(sum(s.sum() for s in remaining)/sum(map(len, remaining)))) if remaining else None)
    return dict(original_MSE_s2=total, violating_contribution_s2=bad,
                violating_share_of_loss_percent=100*bad/total if total else 0.,
                compatible_contribution_original_denominators_s2=total-bad,
                filtered_MSE_s2=filtered, filtered_RMSE_s=math.sqrt(filtered) if filtered is not None else None,
                original_events=len(squares), retained_events=len(remaining),
                events_with_all_pairs_removed=len(squares)-len(remaining), original_pairs=total_pairs,
                retained_pairs=sum(map(len, remaining)), weighting=weighting)


def audit(run: Path, output: Path, trial: int | None, tolerance: float,
          full: bool = False, device: str = 'cpu') -> None:
    """Audit all admissible events using the same P-reader as the inversion."""
    number, snapshot = choose_trial(run, trial)
    folder = run/'optuna'/f'trial_{number:04d}'
    result = folder/'result.hd5'
    grid, a = grid_from_result(result)
    config = json.loads((run/'manifest.json').read_text())
    preprocessing = Path(config['preprocessing'])
    import yaml
    settings = yaml.safe_load((run/'eikonal_inversion.yaml').read_text())
    splits = json.loads((run/'datasets.json').read_text())
    membership = {eid: name for name in ('training','validation','test') for eid in splits[name]}
    if len(membership) != sum(len(splits[name]) for name in ('training','validation','test')):
        raise ValueError('Dataset overlap.')
    logging.info('Reading absolute P picks only; no Eikonal solve, optimizer or GPU.')
    events, input_audit = read_arrivals(preprocessing, grid, settings['max_pick_spread_seconds'])
    if {e.id for e in events} != set(membership):
        raise ValueError('Current accepted arrivals disagree with pinned run memberships.')
    output.mkdir(parents=True, exist_ok=True)
    write_json(output/'input_audit.json', input_audit)
    max_s = float(grid.maximum.max())
    stations = defaultdict(lambda:dict(pairs=0,violating_pairs=0,events=set(),violating_events=set(),max_excess_s=0.))
    totals = {name:dict(events=0,pairs=0,violating_pairs=0,events_with_violation=0,
                         events_with_no_compatible_pair=0,physical_lower_bound_sum=0.,max_excess_s=0.,
                         excess_count_above_seconds={str(t):0 for t in (.1,.5,1.,2.)})
              for name in ('training','validation','test','all')}
    event_rows = []
    pair_fields = ['dataset','event_id','station1','station2','observed_delta_t_s',
                   'station_separation_km','physical_bound_s','excess_s','violates',
                   'physical_squared_excess_s2','initial_residual_s','best_trial_residual_s']
    losses = {name:{label:([],[]) for label in ('initial','final')} for name in ('training','validation','test')}
    coverage = defaultdict(int)
    fresh_residuals = {}
    if full:
        # main() holds idle_guard throughout this path. No gradients or optimizer.
        from scipy.special import expit
        fields = dict(initial=grid.reference, final=grid.minimum+(grid.maximum-grid.minimum)*expit(a))
        pending_events = [e for e in events if membership[e.id] in ('validation','test')]
        with h5py.File(output/'diagnostic_validation_test_residuals.hd5','w') as destination:
            for label,field in fields.items():
                times=travel_times(grid,field,pending_events,settings['solver']['refinement'],device)
                for event,values in zip(pending_events,times):
                    error=event.observed-(values[event.pair_i]-values[event.pair_j])
                    fresh_residuals[(event.id,label)]=error
                    destination.require_group(event.id).create_dataset(label+'_residual_s',data=error)
    with h5py.File(result,'r') as saved, (output/'all_pairs.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=pair_fields);writer.writeheader()
        for index,event in enumerate(events):
            name=membership[event.id]
            distance=np.linalg.norm(event.receivers[event.pair_i]-event.receivers[event.pair_j],axis=1)
            bound=distance*max_s
            excess=np.maximum(0.,np.abs(event.observed)-bound)
            mask=excess>tolerance
            for key in (name,'all'):
                d=totals[key];d['events']+=1;d['pairs']+=event.n_pairs;d['violating_pairs']+=int(mask.sum())
                d['events_with_violation']+=int(mask.any());d['events_with_no_compatible_pair']+=int(mask.all())
                d['physical_lower_bound_sum']+=float(np.mean(excess**2))
                d['max_excess_s']=max(d['max_excess_s'],float(excess.max()))
                for threshold in d['excess_count_above_seconds']:
                    d['excess_count_above_seconds'][threshold]+=int(np.sum(excess>float(threshold)))
            record=dict(dataset=name,event_id=event.id,stations=len(event.stations),pairs=event.n_pairs,
                        violating_pairs=int(mask.sum()),max_excess_s=float(excess.max()),
                        continuous_event_MSE_lower_bound_s2=float(np.mean(excess**2)))
            existing=saved['events'].get(event.id)
            residual={}
            if existing is not None:
                if list(existing['station_ids'].asstr()[()]) != list(event.stations):
                    raise ValueError('Station order changed.')
                if not np.array_equal(existing['pair_station_indices'][()],np.column_stack((event.pair_i,event.pair_j))):
                    raise ValueError('Pair ordering changed.')
                if not np.allclose(existing['observed_delta_t_s'][()],event.observed,atol=1e-10,rtol=0):
                    raise ValueError('Observed picks changed.')
                for label in ('initial','final'):
                    residual[label]=existing[label+'_residual_s'][()]
            elif full:
                residual={label:fresh_residuals[(event.id,label)] for label in ('initial','final')}
            if residual:
                coverage[name]+=1
                for label in ('initial','final'):
                    losses[name][label][0].append(residual[label]);losses[name][label][1].append(mask)
                    weights=(1/(len(splits[name])*event.n_pairs) if settings['arrival_weighting']=='events'
                             else 1/sum(e.n_pairs for e in events if membership[e.id]==name))
                    record[label+'_violating_loss_contribution_s2']=float(np.sum(residual[label][mask]**2))*weights
            event_rows.append(record)
            for k,(i,j) in enumerate(zip(event.pair_i,event.pair_j)):
                for sid in (event.stations[i],event.stations[j]):
                    for scope in (name,'all'):
                        d=stations[(scope,sid)];d['pairs']+=1;d['events'].add(event.id)
                        if mask[k]:
                            d['violating_pairs']+=1;d['violating_events'].add(event.id)
                            d['max_excess_s']=max(d['max_excess_s'],float(excess[k]))
                writer.writerow(dict(dataset=name,event_id=event.id,station1=event.stations[i],station2=event.stations[j],
                    observed_delta_t_s=float(event.observed[k]),station_separation_km=float(distance[k]),
                    physical_bound_s=float(bound[k]),excess_s=float(excess[k]),violates=bool(mask[k]),
                    physical_squared_excess_s2=float(excess[k]**2),
                    initial_residual_s=float(residual['initial'][k]) if residual else '',
                    best_trial_residual_s=float(residual['final'][k]) if residual else ''))
            if (index+1)%500==0:logging.info('Checked %d/%d events',index+1,len(events))
    for d in totals.values():
        d['violating_percent']=100*d['violating_pairs']/d['pairs']
        d['continuous_equal_event_MSE_lower_bound_s2']=d.pop('physical_lower_bound_sum')/d['events']
    station_rows=[]
    for (name,sid),value in stations.items():
        row=dict(dataset=name,station=sid,**value)
        row['events']=len(row['events']);row['violating_events']=len(row['violating_events'])
        row['violating_percent']=100*row['violating_pairs']/row['pairs'];station_rows.append(row)
    station_rows.sort(key=lambda r:(r['dataset'],-r['violating_pairs'],r['station']))
    write_csv(output/'station_ranking.csv',station_rows)
    write_csv(output/'event_ranking.csv',sorted(event_rows,key=lambda r:r['continuous_event_MSE_lower_bound_s2'],reverse=True))
    partitions={}
    for name in ('training','validation','test'):
        if coverage[name]==len(splits[name]):
            partitions[name]={label:loss_partition(*losses[name][label],settings['arrival_weighting']) for label in ('initial','final')}
    if len(partitions)==3:
        partitions['all']={label:loss_partition(
            [r for name in ('training','validation','test') for r in losses[name][label][0]],
            [m for name in ('training','validation','test') for m in losses[name][label][1]],
            settings['arrival_weighting']) for label in ('initial','final')}
    if 'training' in partitions:
        summary=json.loads((folder/'summary.json').read_text())
        for label in ('initial','final'):
            if not np.isclose(partitions['training'][label]['original_MSE_s2'],summary[label]['arrival'],atol=1e-10,rtol=0):
                raise ValueError('Loss reconstruction disagrees with saved summary.')
    report=dict(run=str(run),trial=number,snapshot=snapshot,totals=totals,
        S_max_global_s_km=max_s,threshold_excess_seconds=tolerance,
        loss_partitions=partitions,residual_events_available=dict(coverage),
        top_stations_all=sorted([r for r in station_rows if r['dataset']=='all'],key=lambda r:-r['violating_pairs'])[:20],
        formula='abs(delta_t_obs) <= S_max_global * station_distance',
        assumptions='Continuous isotropic positive bounded slowness; convex domain. Independent of hypocenter.',
        caveat='A data/physics compatibility flag, not proof of wrong picks; small violations can reflect discretization. Physical lower bound is not a rigorous bound on the finite-grid solver.',
        filtered_loss='Same frozen model; pairs removed only in diagnostic calculations. Equal-event means renormalized within retained events; events with zero retained pairs omitted and counted.',
        pending=('None' if full else 'No saved validation/test residuals in this completed trial: actual loss contributions and filtered losses for those sets require deferred forward solves. No missing residual is treated as zero.'),
        test_scope='Explicitly requested all-set diagnostics only; never used for model/hyperparameter selection.',
        new_forward_solves=full,data_or_checkpoints_modified=False)
    write_json(output/'report.json',report)
    (output/'report.html').write_text('<meta charset="utf-8"><title>All-pair physical audit</title><h1>All-event P-pair compatibility audit</h1><p>No forward solves or data changes.</p><pre>'+html.escape(json.dumps(report,indent=2,ensure_ascii=False))+'</pre>',encoding='utf-8')
    print(json.dumps(report,indent=2,ensure_ascii=False))


def main() -> None:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--trial',type=int)
    parser.add_argument('--tolerance-seconds',type=float,default=1e-9)
    parser.add_argument('--full',action='store_true',help='Also compute missing validation/test residuals; refuses while inversion is active')
    parser.add_argument('--device',choices=('cpu','gpu'),default='cpu')
    args=parser.parse_args()
    if args.tolerance_seconds<0:parser.error('Tolerance must be nonnegative.')
    os.nice(10)
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(message)s')
    if args.full:
        preprocessing=Path(json.loads((args.run_dir/'manifest.json').read_text())['preprocessing'])
        with idle_guard(args.run_dir.resolve(),preprocessing):
            audit(args.run_dir.resolve(),args.output.resolve(),args.trial,args.tolerance_seconds,True,args.device)
    else:
        audit(args.run_dir.resolve(),args.output.resolve(),args.trial,args.tolerance_seconds)


if __name__=='__main__':
    try:main()
    except RuntimeError as error:
        print(str(error),file=sys.stderr)
        raise SystemExit(2)
