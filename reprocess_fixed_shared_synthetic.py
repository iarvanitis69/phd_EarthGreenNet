"""One synthetic event revisit with immutable previously shared voxel a values.

Standalone constrained diagnostic. The original ModelState, Transaction, search,
ray tracing, slowness bounds, sigmoid and Eikonal code are not edited. Free
parameters remain one scalar per first-event ray plus a common XYZ/t0. A fixed
physical-a mask overrides averaging only at the user-specified shared voxels.
The constrained result is exported separately, not as an ordinary checkpoint.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from dataclasses import replace
from datetime import datetime
import hashlib
import html
import json
import logging
from pathlib import Path
import shutil
import sqlite3
import time

import h5py
import numpy as np
import optuna
from scipy.special import expit
import yaml

from incremental_eikonal_inversion.compare_averaging import decode
from incremental_eikonal_inversion.compare_smoothing import truth_problem, state_id
from incremental_eikonal_inversion.data import Hypothesis
from incremental_eikonal_inversion.diagnostics import distribution
from incremental_eikonal_inversion.engine import candidate, GeometryNotSettled
from incremental_eikonal_inversion.eikonal import Eikonal
from incremental_eikonal_inversion.evaluation import metrics
from incremental_eikonal_inversion.rays import extract
from incremental_eikonal_inversion.search import search, bounds, narrowed
from incremental_eikonal_inversion.state import ModelState, Transaction
from incremental_eikonal_inversion.storage import load, create_run
from incremental_eikonal_inversion.verification import code_id
from diagnose_incremental_recovery import archived_trials

ROOT=Path(__file__).resolve().parent
DEFAULT_SOURCE=ROOT/'incremental_eikonal_inversion/outputs/2026_12_06_01_50_21_SMOOTHING/adaptive/smooth/lambda_0/forward'


class FixedSharedTransaction(Transaction):
    """Ordinary arithmetic mean outside the mask; no new mean inside it."""
    def raw_values(self,cells):
        cells=np.asarray(cells,dtype=int)
        locked=self.base.fixed_mask.ravel()[cells]
        data=np.empty(len(cells));counts=np.empty(len(cells),dtype=np.int64)
        if np.any(~locked):
            data[~locked],counts[~locked]=super().raw_values(cells[~locked])
        # The stored values are read directly, even after all rays leave a cell.
        # aggregates()/averaging is never called for these fixed cell IDs.
        data[locked]=self.base.fixed_a.ravel()[cells[locked]]
        for i in np.flatnonzero(locked):
            cell=int(cells[i])
            counts[i]=len(self.cells[cell]) if cell in self.cells else self.base.N.flat[cell]
        return data,counts

    def overlay_components(self,cells):
        data,counts=self.raw_values(cells)
        return data,np.zeros(len(data)),data.copy(),counts

    def commit(self):
        raise RuntimeError('Constrained diagnostic results must use their separate export; ordinary checkpoint commit is disabled')


class FixedSharedState(ModelState):
    """An immutable copied base for all candidates of this one constrained study."""
    def __init__(self,source,config,fixed_ids):
        super().__init__(source.grid,config)
        if self.mode!='arithmetic' or self.smoothing['lambda']!=0:
            raise ValueError('This diagnostic requires arithmetic averaging and zero spatial smoothing')
        for key in ('a','a_data','a_neighbors','ever_traversed','A','W','N','version','cell_version',
                    'voxel_rays','voxel_lengths','rays','hypotheses','reprocessings'):
            setattr(self,key,deepcopy(getattr(source,key)))
        self.fixed_mask=np.zeros(self.grid.shape,dtype=bool)
        self.fixed_mask.ravel()[fixed_ids]=True
        self.fixed_a=source.a.copy()
        self.fixed_mask.setflags(write=False);self.fixed_a.setflags(write=False)
        self.validate()

    def transaction(self):
        return FixedSharedTransaction(self)


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def region_error(slow,truth,mask):
    if not mask.any():return dict(voxels=0,relative_error_percent=None)
    numerator=float(np.sum((slow[mask]-truth[mask])**2));denominator=float(np.sum(truth[mask]**2))
    return dict(voxels=int(mask.sum()),relative_error_percent=float(100*np.sqrt(numerator/denominator)),
                squared_error_sum=numerator,squared_truth_sum=denominator,
                slowness_rmse_s_per_km=float(np.sqrt(numerator/mask.sum())))


def evaluate_field(slow,hypotheses,events,true_h,truth,masks,solver):
    residuals=[];rows=[]
    for event in events:
        h=hypotheses[event.id];travel=solver.sample(solver.solve(slow,h.xyz),event.receivers)
        residual=h.t0+travel-event.observed;residuals.append(residual)
        rows.append(dict(event_id=event.id,rmse_ms=float(1000*np.sqrt(np.mean(residual**2))),
                         mse_s2=float(np.mean(residual**2)),residual_s=residual.tolist(),
                         travel_s=travel.tolist(),xyz=h.xyz.tolist(),t0=h.t0,
                         hypocenter_error_m=float(1000*np.linalg.norm(h.xyz-true_h[event.id].xyz)),
                         epicenter_error_m=float(1000*np.linalg.norm(h.xyz[:2]-true_h[event.id].xyz[:2])),
                         signed_origin_error_ms=float(1000*(h.t0-true_h[event.id].t0)),
                         absolute_origin_error_ms=float(1000*abs(h.t0-true_h[event.id].t0))))
    return dict(slowness={key:region_error(slow,truth,mask) for key,mask in masks.items()},
                arrivals=metrics(residuals),events=rows)


def invariant_checks(state,events,solver):
    """Exercise locked-cell departure, independent trials, free means and FMM."""
    ids=np.arange(state.a.size);fixed=state.fixed_mask.ravel();signature=state_id(state)
    first=state.transaction();second=state.transaction();ray=state.rays[events[0].id,events[0].stations[0]]
    first.replace_ray(replace(ray,contribution=-1.8))
    second.replace_ray(replace(ray,contribution=1.6))
    np.testing.assert_array_equal(first.overlay_a(ids)[fixed],state.fixed_a.ravel()[fixed])
    np.testing.assert_array_equal(second.overlay_a(ids)[fixed],state.fixed_a.ravel()[fixed])
    assert np.any(first.overlay_a(ids)[~fixed]!=second.overlay_a(ids)[~fixed])
    leaving=state.transaction()
    for old in state.rays.values():
        leaving.replace_ray(replace(old,lengths={c:l for c,l in old.lengths.items() if not fixed[c]}))
    data,_,effective,counts=leaving.overlay_components(ids)
    assert not np.any(counts[fixed])
    np.testing.assert_array_equal(effective[fixed],state.fixed_a.ravel()[fixed])
    assert not set(leaving._aggregate_cache).intersection(np.flatnonzero(fixed))
    source=state.hypotheses[events[0].id].xyz
    old=solver.solve(state,source);inc=solver.solve(first,source,old)
    full=solver.solve(first,source,force_full=True)
    field_error=float(np.max(abs(inc.times-full.times)))
    np.testing.assert_allclose(inc.times,full.times,rtol=0,atol=1e-10)
    materialized=first.slowness_values(ids).reshape(state.grid.shape)
    np.testing.assert_allclose(solver.node_values(first),(solver.cell_map@materialized.ravel()).reshape(solver.shape),rtol=0,atol=1e-15)
    assert state_id(state)==signature
    return dict(trial_independence=True,fixed_values_unchanged_after_all_rays_leave=True,
                no_mean_computed_at_fixed_cells=True,sparse_vs_dense_fields_agree=True,
                full_vs_incremental_max_difference_s=field_error,base_unchanged=True)


def export_result(folder,state,result,slow,a,truth,masks,config,report,events):
    """Export an explicitly constrained field, with fixed mask and provenance."""
    ids=np.arange(a.size);_,_,_,counts=result.transaction.overlay_components(ids)
    rays=dict(state.rays);rays.update(result.transaction.rays)
    hypotheses={eid:h.copied() for eid,h in state.hypotheses.items()}
    hypotheses[events[0].id]=result.hypothesis.copied()
    path=folder/'constrained_result.hd5'
    with h5py.File(path,'w') as archive:
        archive.attrs.update(schema='standalone_fixed_shared_diagnostic_v1',config_id=config['config_id'],
            ordinary_checkpoint=False,parameterization='one a per ray outside immutable fixed voxel values',
            distance_unit='km',slowness_unit='s/km',time_unit='s',metadata=json.dumps(report['after']))
        g=archive.create_group('grid')
        for key in ('centers','origin','spacing','depth','reference','minimum','maximum'):
            g.create_dataset(key,data=getattr(state.grid,key))
        m=archive.create_group('model')
        for key,value in dict(a=a,slowness=slow,velocity=1/slow,N=counts.reshape(a.shape),
                              previous_a=state.a,previous_slowness=state.slowness,truth=truth).items():
            m.create_dataset(key,data=value)
        fixed=archive.create_group('fixed_constraint');fixed.create_dataset('mask',data=state.fixed_mask)
        fixed.create_dataset('a_values',data=state.fixed_a[state.fixed_mask])
        for key,mask in masks.items():archive.create_dataset('evaluation_masks/'+key,data=mask)
        rgroup=archive.create_group('rays')
        for j,ray in enumerate(rays.values()):
            r=rgroup.create_group(str(j));r.attrs.update(event_id=ray.event_id,station_id=ray.station_id,
                                                       a_ray=ray.contribution)
            r.create_dataset('path',data=ray.path);r.create_dataset('voxel_ids',data=list(ray.lengths))
            r.create_dataset('lengths_km',data=list(ray.lengths.values()))
        for j,(eid,h) in enumerate(hypotheses.items()):
            g=archive.create_group('events/'+str(j));g.attrs.update(event_id=eid,t0=h.t0)
            g.create_dataset('xyz',data=h.xyz)
        archive.create_dataset('reprocessed_event_free_a_ray',data=[result.parameters[s] for s in events[0].stations])


def html_report(report,folder):
    def table(headers,rows):
        return '<table><tr>'+''.join('<th>'+html.escape(str(v))+'</th>' for v in headers)+'</tr>'+''.join(
            '<tr>'+''.join('<td>'+html.escape(str(v))+'</td>' for v in row)+'</tr>' for row in rows)+'</table>'
    body=['<!doctype html><html lang="el"><meta charset="utf-8"><title>Επανεπεξεργασία με κλειδωμένα κοινά voxels</title>',
          '<style>body{font:16px/1.5 system-ui;max-width:1250px;margin:32px auto;padding:0 20px}table{border-collapse:collapse;width:100%;margin:24px 0}th,td{border:1px solid #ccd4dd;padding:8px}th{background:#edf4f8}img{max-width:100%}</style>',
          '<h1>Επανεπεξεργασία του πρώτου συνθετικού event</h1>',
          '<p>Αφετηρία το αποθηκευμένο μοντέλο σφάλματος 6,04%. Οι τρεις ενημερωμένες τιμές a στα κοινά voxels παραμένουν απολύτως σταθερές, ακόμη και αν αλλάξουν οι διαδρομές. Δεν εφαρμόζεται νέος μέσος στα κλειδωμένα voxels. Οι ελεύθερες παράμετροι παραμένουν δύο a_ray και ο κοινός χωροχρόνος του πρώτου event. Χωρίς χωρική εξομάλυνση, με τον ίδιο forward solver και τα αρχικά όρια επανεπεξεργασίας.</p>']
    rows=[]
    for name in ('initial','before','after'):
        r=report[name];s=r['slowness'];rows.append([name,*[f"{s[k]['relative_error_percent']:.4f}" for k in ('common_true_25','fixed_shared','remaining_of_25')],
            *[f"{e['rmse_ms']:.4f}" for e in r['events']],f"{r['arrivals']['rmse_ms']:.4f}"])
    body.append(table(['Μοντέλο','Σφάλμα στα ίδια 25 %','Σφάλμα στα 3 κλειδωμένα %','Σφάλμα στα υπόλοιπα 22 %','RMSE event 0 ms','RMSE event 1 ms','RMSE συνολικά ms'],rows))
    rows=[]
    for name in ('initial','before','after'):
        for e in report[name]['events']:
            rows.append([name,e['event_id'],e['hypocenter_error_m'],e['epicenter_error_m'],e['absolute_origin_error_ms']])
    body.append(table(['Μοντέλο','Event','Σφάλμα υποκέντρου m','Σφάλμα επικέντρου m','Σφάλμα t0 ms'],rows))
    body.append('<h2>Περιορισμοί και έλεγχοι</h2><p>Τα κλειδωμένα flat IDs είναι '+html.escape(str(report['fixed_voxel_ids']))+
                ', με a '+html.escape(str(report['fixed_a_values']))+'. Μέγιστη μεταβολή κλειδωμένων a στο επιλεγμένο αποτέλεσμα: '+str(report['max_fixed_a_change'])+'.</p>')
    selected=report['selected']
    body.append('<p>Επιλεγμένη λύση: '+html.escape(str(selected['parameters']))+', XYZ '+html.escape(str(selected['xyz']))+
                ', t0 '+str(selected['t0'])+' s. Το objective περιλαμβάνει τα MSE και των δύο events. '+
                'Τα a των κοινών voxels είναι σταθερές του πειράματος και δεν συμμετέχουν στην αναζήτηση.</p>')
    body.append('<p>Αριθμητικά όρια τοπικής αναζήτησης: '+html.escape(str(report['search_region']))+'. Η μέθοδος δεν διεύρυνε τα όρια. Οι αρχικές κλειδωμένες θέσεις παραμένουν ίδιες σε όλη τη μελέτη.</p>')
    osc=report['oscillations'];body.append('<h2>Ταλαντώσεις</h2>')
    body.append(table(['Trials','Αποδεκτά','Επιβεβαιωμένοι κύκλοι','Εξάντληση 12 επαναλήψεων','Ποσοστό προβληματικών'],
        [[osc['attempts'],osc['accepted'],osc['cycles'],osc['iteration_budget_exhausted'],osc['problematic_percent']]]))
    body.append('<p>Ο κύκλος απαιτεί επανάληψη διαδρομών, μηκών, ενεργού a και χρόνων. Ίδια voxels από μόνα τους δεν αρκούν. Τα traces περιέχουν max|Δa|, L2 Δa, Added/Removed και Δτ. Το πείραμα περιλαμβάνει μία επανεπεξεργασία του πρώτου event και δεν αποδεικνύει σύγκλιση ενός πλήρους κύκλου αλληλεξαρτώμενων events.</p>')
    if report.get('oscillation_example'):
        example=report['oscillation_example']
        body.append('<p>Συγκεκριμένο παράδειγμα: στο trial '+str(example['trial'])+' η ακτίνα S1 εισέρχεται στα μη κλειδωμένα voxels '+
                    html.escape(str(example['switching_voxels']))+' και στη συνέχεια τα εγκαταλείπει, επαναλαμβάνοντας κύκλο '+
                    str(example['cycle_length'])+' επαναλήψεων. Στα συγκεκριμένα voxels το a εναλλάσσεται μεταξύ '+
                    str(example['a_when_absent'])+' και '+str(example['a_when_present'])+
                    '. Οι τιμές των κλειδωμένων voxels παραμένουν σταθερές. Άρα υπάρχουν ταλαντώσεις που προκαλούνται και από τη δυναμική είσοδο/έξοδο της ίδιας ακτίνας σε μη κοινά voxels.</p>')
    body.append('<p>Η επιλεγμένη λύση έχει '+str(selected['geometry_passes'])+' εσωτερικές επαναλήψεις και τελικό υπόλοιπο σταθερού σημείου '+
                str(selected['numerical_residuals']['a_fixed_point_residual'])+'. Η βελτίωση των χρόνων και του πεδίου S δεν συνοδεύεται υποχρεωτικά από βελτίωση του υποκέντρου· τα σχετικά σφάλματα αναφέρονται χωριστά.</p>')
    body.append('<p>Το HDF5 είναι χωριστό constrained διαγνωστικό αποτέλεσμα. Τα κλειδωμένα a είναι ρητές σταθερές και δεν προκύπτουν από νέο μέσο· το αρχείο δεν παρουσιάζεται ως κοινό checkpoint της μη τροποποιημένης μεθόδου.</p>')
    body.append('<img src="inner_iterations.png" alt="Εσωτερικές μεταβολές ανά trial"><p><a href="report.json">Πλήρης αναφορά</a> · <a href="search/trial_losses.csv">Trials</a> · <a href="constrained_result.hd5">Constrained μοντέλο</a></p></html>')
    (folder/'report.html').write_text('\n'.join(body),encoding='utf-8')


def plot_traces(records,folder):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    for r in records:
        trace=r['attrs'].get('inner_trace',r['attrs'].get('rejection_diagnostics',{}).get('inner_trace',[]))
        if not trace:continue
        color='tab:blue' if r['state']=='COMPLETE' else 'tab:red'
        epochs=[t['iteration'] for t in trace]
        axes[0].plot(epochs,[max(t['max_abs_delta_a'],1e-16) for t in trace],alpha=.3,color=color)
        axes[1].plot(epochs,[max(max(map(abs,t['travel_time_changes_s']),default=0),1e-16) for t in trace],alpha=.3,color=color)
    for ax in axes:ax.set_yscale('log');ax.set_xlabel('Inner geometry iteration');ax.grid(alpha=.3)
    axes[0].set_ylabel('Max absolute delta a');axes[1].set_ylabel('Max absolute delta travel time (s)')
    fig.suptitle('Accepted trials: blue; rejected trials: red')
    fig.tight_layout();fig.savefig(folder/'inner_iterations.png',dpi=160);plt.close(fig)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,default=DEFAULT_SOURCE)
    parser.add_argument('--output',type=Path)
    args=parser.parse_args(argv);source=args.source.resolve()
    original_config=yaml.safe_load((source/'configuration.yaml').read_text())
    grid,truth_a,events,true_h=truth_problem(original_config,'smooth')
    base,metadata=load(source/'result.hd5',grid,original_config)
    core_before=code_id();source_hashes={str(p):sha(p) for p in source.rglob('*') if p.is_file()}
    event=events[0];other_event=events[1]
    first_cells=set().union(*(set(r.lengths) for rid,r in base.rays.items() if rid[0]==event.id))
    other_cells=set().union(*(set(r.lengths) for rid,r in base.rays.items() if rid[0]==other_event.id))
    fixed_ids=sorted(first_cells&other_cells)
    if len(fixed_ids)!=3:raise RuntimeError('The source no longer has the expected three shared voxels')
    config=deepcopy(original_config)
    config['fixed_shared_diagnostic']=dict(source=str(source),event_id=event.id,fixed_voxel_ids=fixed_ids,
        fixed_a=[float(base.a.flat[i]) for i in fixed_ids],
        parameterization='unchanged: one scalar per ray plus shared XYZ/t0; fixed mask overrides cell averaging',
        smoothing_applied=False)
    config['config_id']=hashlib.sha256(json.dumps({k:v for k,v in config.items() if k!='config_id'},sort_keys=True).encode()).hexdigest()
    folder=args.output or create_run(config,prefix='FIXED_SHARED_REPROCESS');folder.mkdir(parents=True,exist_ok=True)
    (folder/'configuration.yaml').write_text(yaml.safe_dump(config,sort_keys=False))
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(levelname)s %(message)s',
        handlers=[logging.FileHandler(folder/'reprocess.log'),logging.StreamHandler()],force=True)
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    started=time.perf_counter();state=FixedSharedState(base,config,fixed_ids);signature=state_id(state)
    truth=grid.minimum+(grid.maximum-grid.minimum)*expit(truth_a)
    solver=Eikonal(grid,config['solver']);common=np.zeros(grid.shape,bool)
    for e in events:
        h=true_h[e.id]
        for ray in extract(solver,solver.solve(truth,h.xyz),e,h,{sid:0. for sid in e.stations},config['rays']):
            common.ravel()[list(ray.lengths)]=True
    if common.sum()!=25:raise RuntimeError('The original evaluation mask must contain 25 voxels')
    masks=dict(common_true_25=common,fixed_shared=state.fixed_mask,remaining_of_25=common&~state.fixed_mask,
               remaining_whole_grid=~state.fixed_mask,whole_grid=np.ones(grid.shape,bool))
    prior_h={eid:h.copied() for eid,h in base.hypotheses.items()};catalog={e.id:e.reference.copied() for e in events}
    original=bounds(solver,event,config);region=narrowed(original,prior_h[event.id],config,grid)
    report=dict(source=str(source),output=str(folder),free_parameterization='2 a_ray + X/Y/Z/t0 of event multiple_0',
        original_config_id=original_config['config_id'],config_id=config['config_id'],fixed_voxel_ids=fixed_ids,
        fixed_a_values=state.fixed_a[state.fixed_mask].tolist(),
        search_region=dict(lower=region.lower.tolist(),upper=region.upper.tolist(),t0=[region.time_lower,region.time_upper],
                           ray_a_bounds=config['search']['ray_a_bounds'],max_trials=config['search']['local_trials'],
                           max_inner_iterations=config['processing']['max_geometry_passes']),
        initial=evaluate_field(grid.reference,catalog,events,true_h,truth,masks,solver),
        before=evaluate_field(base.slowness,prior_h,events,true_h,truth,masks,solver),
        invariant_checks=invariant_checks(state,events,solver),new_real_data_used=False)
    (folder/'before.json').write_text(json.dumps(report,indent=2))
    best=search(state,event,{e.id:e for e in events},solver,config,folder/'search')
    assert state_id(state)==signature
    ids=np.arange(base.a.size);effective=best.transaction.overlay_a(ids).reshape(grid.shape)
    slow=best.transaction.slowness_values(ids).reshape(grid.shape)
    np.testing.assert_array_equal(effective[state.fixed_mask],state.fixed_a[state.fixed_mask])
    np.testing.assert_array_equal(slow[state.fixed_mask],base.slowness[state.fixed_mask])
    full=solver.solve(slow,best.hypothesis.xyz,force_full=True)
    np.testing.assert_allclose(best.field.times,full.times,rtol=0,atol=1e-10)
    after_h=deepcopy(prior_h);after_h[event.id]=best.hypothesis.copied()
    report['after']=evaluate_field(slow,after_h,events,true_h,truth,masks,solver)
    report['max_fixed_a_change']=float(np.max(abs(effective[state.fixed_mask]-state.fixed_a[state.fixed_mask])))
    report['full_vs_candidate_max_difference_s']=float(np.max(abs(full.times-best.field.times)))
    report['selected']=dict(parameters=best.parameters,xyz=best.hypothesis.xyz.tolist(),t0=best.hypothesis.t0,
                            score=best.score,losses=best.losses,geometry_passes=best.geometry_passes,
                            numerical_residuals=best.numerical_residuals,inner_trace=best.inner_trace)
    report['newly_shared_stored_ray_cells']=sorted((set().union(*(set(r.lengths) for r in best.transaction.rays.values()))&other_cells)-set(fixed_ids))
    records=archived_trials(folder/'search');audit=[]
    for r in records:
        h,parameters=decode(event,r['params'])
        assert region.contains(h) and original.contains(h)
        if r['state']!='COMPLETE':continue
        result=candidate(state,event,h,parameters,{e.id:e for e in events},solver,config)
        values=result.transaction.overlay_a(ids)
        np.testing.assert_array_equal(values[state.fixed_mask.ravel()],state.fixed_a.ravel()[state.fixed_mask.ravel()])
        np.testing.assert_allclose(result.score,r['value'],rtol=0,atol=1e-12)
        audit.append(dict(number=r['number'],max_frozen_a_change=0.,score=result.score))
    rejected=[r for r in records if r['state']!='COMPLETE'];diagnostics=[r['attrs'].get('rejection_diagnostics',{}) for r in rejected]
    report['oscillations']=dict(attempts=len(records),accepted=len(audit),
        cycles=sum(d.get('convergence_state')=='cycle' for d in diagnostics),
        iteration_budget_exhausted=sum(d.get('convergence_state')=='iteration_budget_exhausted' for d in diagnostics),
        problematic_percent=100*len(rejected)/len(records),cycle_lengths=[d.get('cycle_length') for d in diagnostics if d.get('convergence_state')=='cycle'],
        internal_iterations=distribution([r['attrs'].get('geometry_passes',r['attrs'].get('rejection_diagnostics',{}).get('geometry_passes',0)) for r in records]),
        rejected_trial_diagnostics=diagnostics)
    report['all_accepted_trials_constraint_audit']=audit
    report['base_unchanged']=state_id(state)==signature
    report['source_files_unchanged']=all(sha(Path(p))==digest for p,digest in source_hashes.items())
    report['production_code_id_unchanged']=code_id()==core_before
    assert report['base_unchanged'] and report['source_files_unchanged'] and report['production_code_id_unchanged']
    report['source_sha256']=source_hashes
    report['wall_s']=time.perf_counter()-started
    report['solver_stats']=solver.stats
    export_result(folder,state,best,slow,effective,truth,masks,config,report,events)
    (folder/'report.json').write_text(json.dumps(report,indent=2))
    plot_traces(records,folder);html_report(report,folder)
    shutil.copyfile(__file__,folder/'reprocess_fixed_shared_synthetic.py')
    print(folder/'report.html',flush=True)
    return 0


if __name__=='__main__':raise SystemExit(main())
