"""Rebuild local numerical/computational reports without optimization or input edits."""
from __future__ import annotations
from copy import deepcopy
from datetime import datetime
import html
import json
from pathlib import Path
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import h5py
import numpy as np
import yaml
from eikonal_inversion.data import Grid,document
from new_idea_eikonal.data.loader import Event
from new_idea_eikonal.spacetime.hypoinverse import Hypothesis,utc
from new_idea_eikonal.forward.eikonal import Forward
from new_idea_eikonal.evaluation.metrics import evaluate
from new_idea_eikonal.evaluation.comparison import compare
from new_idea_eikonal.training.checkpoint import atomic_json,load,field_hash

def reference_events(root,metrics,config):
    """Reconstruct only the four pilot events from the inspected boundaries schema."""
    model=root/'pilot/selected_model.hd5'
    with h5py.File(model,'r') as f:
        centers=f['voxel_centers'][()];shape=f['reference_slowness'].shape
        spacing=np.array([np.diff(centers[...,axis],axis=axis).flat[0] for axis in range(3)])
        origin=centers[0,0,0]-.5*spacing
        grid=Grid(centers,origin,spacing,f['voxel_depth'][()],f['reference_slowness'][()],
                  f['min_slowness'][()],f['max_slowness'][()])
    sets={name:[] for name in ('training','validation')}
    with h5py.File(Path(config['preprocessing'])/'boundaries.hd5','r') as handle:
        statuses=handle['collections/boundaries/events']
        for name in sets:
            for row in metrics['epochs'][-1][name]['event_details']:
                eid=row['event'];status=next(s for s,g in statuses.items() if eid in g)
                group=statuses[status][eid];origin_doc=document(group['event.json'])['data'][status]
                receivers={}
                for key,ds in group.items():
                    if key=='event.json':continue
                    doc=document(ds)
                    if doc.get('type')=='station':
                        payload=doc['data'][status];receivers[payload['station']]=payload['cart']
                anchor=utc(row['UTC_anchor'])
                sets[name].append(Event(eid,tuple(row['stations']),np.array([receivers[s] for s in row['stations']]),
                    np.array(row['observed_relative_s']),np.ones(len(row['stations'])),
                    Hypothesis(np.array(origin_doc['cart']),(utc(origin_doc['time'])-anchor).total_seconds()),
                    row['UTC_anchor'],dict(source='boundaries event.json')))
    return grid,sets

def build():
    root=Path(__file__).resolve().parents[1];outputs=root/'outputs';destination=root/'reports'
    comparison=compare(outputs/'LSQR_CPU/pilot',outputs/'LBFGSB_CPU/pilot')
    atomic_json(destination/'pilot_comparison.json',comparison)
    config=yaml.safe_load((outputs/'LSQR_CPU/configuration.yaml').read_text())
    baseline_metrics=json.loads((outputs/'LSQR_CPU/pilot/final_metrics.json').read_text())
    grid,sets=reference_events(outputs/'LSQR_CPU',baseline_metrics,config)
    forward=Forward(grid,config)
    baseline={name:evaluate(forward,np.zeros(grid.shape),events,{},config) for name,events in sets.items()}
    homogeneous=[];constant=float(np.median(grid.reference))
    for refinement in (1,2,4):
        settings=deepcopy(config);settings['solver']['refinement']=refinement
        solver=Forward(grid,settings);start=time.perf_counter()
        for event in sets['training']:
            times,_=solver.times(np.full(grid.shape,constant),event.reference.xyz,event.receivers)
            analytic=np.linalg.norm(event.receivers-event.reference.xyz,axis=1)*constant
            homogeneous.append(dict(refinement=refinement,event=event.id,
                velocity_km_s=1/constant,numerical_times_s=times,analytic_times_s=analytic,
                RMSE_s=float(np.sqrt(np.mean((times-analytic)**2))),
                max_absolute_error_s=float(np.max(np.abs(times-analytic))),
                relative_RMSE=float(np.linalg.norm(times-analytic)/np.linalg.norm(analytic)),
                cumulative_wall_s=time.perf_counter()-start))
            print('Homogeneous pilot geometry:',event.id,'refinement',refinement,flush=True)
    independence={};rows=[]
    for name in ('LSQR_CPU','LBFGSB_CPU'):
        run=outputs/name;metrics=json.loads((run/'pilot/final_metrics.json').read_text())
        checks=[];selected_previous=None
        for event_dir in sorted((run/'pilot/epoch_000').iterdir()):
            base,_=load(event_dir/'base.npz');digest=field_hash(base)
            for p in event_dir.glob('trial_*.npz'):
                _,state=load(p)
                if state['base_hash']!=digest:raise ValueError('Trial/base hash mismatch')
            if selected_previous is None:
                if np.any(base):raise ValueError('First event did not start at zero')
            elif not np.array_equal(base,selected_previous):raise ValueError('Selected field not transferred')
            selected=json.loads((event_dir/'selected.json').read_text())
            selected_previous,_=load(event_dir/f"trial_{selected['trial']:05d}.npz")
            checks.append(dict(event=event_dir.name,all_trial_base_hashes_match=True))
        independence[name]=checks
        e=metrics['epochs'][-1]
        rows.append(dict(method=name,training_RMSE_s=e['training']['RMSE_s'],validation_RMSE_s=e['validation']['RMSE_s'],
            completed_trials=metrics['completed_trials'],completed_trial_solves=metrics['completed_trial_solves'],
            optimization_wall_s=metrics['completed_optimizer_wall_s'],training_stage_wall_s=metrics['cumulative_wall_s'],
            process_peak_RSS_mb=e['process_peak_RSS_mb'],sensitive_voxels=metrics['sensitivity']['significant_voxels']))
    report=dict(pilot_rows=rows,initial_frozen_reference_baseline=baseline,
        numerical={name:json.loads((outputs/name/'verification.json').read_text()) for name in ('LSQR_CPU','LBFGSB_CPU')},
        physical_pilot_geometry_homogeneous_checks=homogeneous,trial_independence_on_real_pilot=independence,
        initial_source_audit=json.loads((outputs/'LSQR_CPU/input_audit.json').read_text())['initial_source_checks'],
        exclusions=json.loads((outputs/'LSQR_CPU/input_audit.json').read_text())['explicit_new_exclusions'],
        caveats=['Only two training and two validation events, not a population-wide kernel comparison.',
                 'All actual runs here used CPU; CUDA path requires a separate configured GPU verification.',
                 'Same-grid synthetic loss improves but known slowness-model recovery worsens slightly; large train is blocked.',
                 'Default LSQR uses verified discrete JVP/VJP. Geometric ray-length gradients failed finite-difference checks.',
                 'Training-stage timing excludes preprocessing input loading and verification; optimizer timing is reported separately.',
                 'No full inversion, test prediction, external origin search or old-algorithm changes were performed.'])
    atomic_json(destination/'implementation_report.json',report)
    columns=list(rows[0]);table='<table border="1"><tr>'+''.join('<th>'+html.escape(k)+'</th>' for k in columns)+'</tr>'
    table+=''.join('<tr>'+''.join('<td>'+html.escape(str(row[k]))+'</td>' for k in columns)+'</tr>' for row in rows)+'</table>'
    page='<meta charset="utf-8"><title>new_idea_eikonal verification</title><h1>Αναφορά αριθμητικής ορθότητας και μικρού pilot</h1>'+table
    page+='<h2>Περιορισμοί</h2><ul>'+''.join('<li>'+html.escape(v)+'</li>' for v in report['caveats'])+'</ul>'
    page+='<h2>Πλήρη αποτελέσματα</h2><pre>'+html.escape(json.dumps(report,indent=2,ensure_ascii=False,default=lambda v:v.tolist()))+'</pre>'
    (destination/'implementation_report.html').write_text(page,encoding='utf-8')

if __name__=='__main__':build()
