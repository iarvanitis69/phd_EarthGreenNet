"""Synthetic fixed-shared-voxel retry by contraction of event spacetime.

Replays the exact original 30 proposals in order. A confirmed cyclic proposal
can start separate two-parameter Optuna studies at prescribed contracted XYZ/t0.
Only stable strict improvements of the best available same-event solution are
accepted. The original studies, numerical code, masks, parameterization and
shared voxel a values are never modified.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import html
import json
import logging
from pathlib import Path
import shutil
import time

import h5py
import numpy as np
import optuna
from scipy.special import expit
import yaml

from diagnose_incremental_recovery import archived_trials
from reprocess_fixed_shared_synthetic import FixedSharedState, invariant_checks, evaluate_field, export_result, sha
from incremental_eikonal_inversion.compare_averaging import decode
from incremental_eikonal_inversion.compare_smoothing import truth_problem, state_id
from incremental_eikonal_inversion.data import Hypothesis
from incremental_eikonal_inversion.eikonal import Eikonal
from incremental_eikonal_inversion.engine import candidate, GeometryNotSettled
from incremental_eikonal_inversion.rays import extract
from incremental_eikonal_inversion.search import bounds, narrowed
from incremental_eikonal_inversion.search import search as original_search
from incremental_eikonal_inversion.storage import load, create_run
from incremental_eikonal_inversion.verification import code_id
from new_idea_eikonal.spacetime.stopping import TrialStopping

ROOT=Path(__file__).resolve().parent
DEFAULT_PARENT=ROOT/'incremental_eikonal_inversion/outputs/2026_12_06_11_58_06_FIXED_SHARED_REPROCESS'
BETAS=(.5,.25,.125,.0625)


def hypothesis_dict(h):
    return dict(xyz=h.xyz.tolist(),t0=h.t0)


def contract(best,bad,beta):
    """Convex combination; no clipping or change to the original search bounds."""
    return Hypothesis(best.xyz+beta*(bad.xyz-best.xyz),float(best.t0+beta*(bad.t0-best.t0)))


def evaluate_proposal(state,event,h,parameters,by_id,solver,config):
    start=time.perf_counter()
    try:
        result=candidate(state,event,h,parameters,by_id,solver,config)
        ids=np.arange(state.a.size)
        values=result.transaction.overlay_a(ids)
        np.testing.assert_array_equal(values[state.fixed_mask.ravel()],state.fixed_a.ravel()[state.fixed_mask.ravel()])
        row=dict(stable=True,score=result.score,losses=result.losses,geometry_passes=result.geometry_passes,
                 convergence_state='converged',inner_trace=result.inner_trace,max_fixed_a_change=0.)
    except GeometryNotSettled as exc:
        row=dict(stable=False,**exc.diagnostics);result=None
    row.update(wall_s=time.perf_counter()-start,spacetime=hypothesis_dict(h),parameters=dict(parameters))
    return row,result


def retry_phase(state,event,bad_h,bad_params,anchor_h,anchor_params,anchor_score,beta,parent_number,
                by_id,solver,config,folder,original,local):
    """Fixed XYZ/t0 study, free ray scalars. Stop at first stable improvement."""
    h=contract(anchor_h,bad_h,beta)
    if not original.contains(h) or not local.contains(h):
        raise RuntimeError('Contracted spacetime escaped the unchanged search domain')
    folder.mkdir(parents=True,exist_ok=True)
    context=dict(parent_trial=parent_number,beta=beta,fixed_spacetime=hypothesis_dict(h),
                 anchor=hypothesis_dict(anchor_h),anchor_score=anchor_score,config_id=config['config_id'],
                 parameter_bounds=config['search']['ray_a_bounds'],base_fingerprint=state_id(state))
    manifest=folder/'context.json'
    if manifest.exists() and json.loads(manifest.read_text())!=context:
        raise RuntimeError('The retry context differs from the persisted study')
    manifest.write_text(json.dumps(context,indent=2))
    sampler=optuna.samplers.TPESampler(seed=config['seed'],n_startup_trials=config['search']['startup_trials'])
    study=optuna.create_study(study_name='fixed_spacetime_ray_scalars',
        storage=f'sqlite:///{folder/"study.sqlite3"}',direction='minimize',sampler=sampler,load_if_exists=True)
    if study.trials:
        raise RuntimeError('This controlled diagnostic expects a new retry folder; source studies are never resumed or changed')
    # First check whether the spacetime change alone helps the bad ray scalars.
    queued=set()
    for params in (bad_params,anchor_params):
        values=tuple(float(params[s]) for s in event.stations)
        if values not in queued:
            study.enqueue_trial({f'a_{j}':v for j,v in enumerate(values)});queued.add(values)
    stop=TrialStopping(config['search']['local_trials'],1,
                       config['search']['local_no_improvement_patience'],
                       config['search']['minimum_relative_loss_improvement'],
                       target_loss=config['search']['target_mse_s2'])
    evaluations=[];solutions={};identity=state_id(state);start=time.perf_counter()

    def objective(trial):
        low,high=config['search']['ray_a_bounds']
        parameters={s:trial.suggest_float(f'a_{j}',low,high) for j,s in enumerate(event.stations)}
        row,result=evaluate_proposal(state,event,h,parameters,by_id,solver,config)
        row['subtrial']=trial.number;evaluations.append(row)
        trial.set_user_attr('fixed_spacetime',hypothesis_dict(h))
        trial.set_user_attr('evaluation',row)
        assert state_id(state)==identity
        if result is None:
            raise optuna.TrialPruned(row['convergence_state'])
        solutions[trial.number]=result
        return result.score

    def callback(study,trial):
        if trial.state==optuna.trial.TrialState.COMPLETE:
            stop.observe(trial.value)
            if trial.value<anchor_score:
                study.stop();return
        if stop.reason is not None:study.stop()

    study.optimize(objective,n_trials=config['search']['local_trials'],callbacks=[callback])
    stable=[t for t in study.trials if t.state==optuna.trial.TrialState.COMPLETE]
    selected=min(stable,key=lambda t:t.value) if stable else None
    solution=solutions[selected.number] if selected else None
    improves=solution is not None and solution.score<anchor_score
    report=dict(**context,attempts=len(evaluations),stable_attempts=sum(r['stable'] for r in evaluations),
        cyclic_attempts=sum(r['convergence_state']=='cycle' for r in evaluations),
        budget_exhausted_attempts=sum(r['convergence_state']=='iteration_budget_exhausted' for r in evaluations),
        stable_improvement_found=bool(improves),best_stable_score=solution.score if solution else None,
        selected_subtrial=selected.number if selected else None,
        wall_s=time.perf_counter()-start,evaluations=evaluations,
        stop_reason='stable_strict_improvement' if improves else stop.reason or 'attempt_budget')
    (folder/'report.json').write_text(json.dumps(report,indent=2))
    return report,solution if improves else None


def assess_result(result,state,events,true_h,truth,masks,solver):
    ids=np.arange(state.a.size);slow=result.transaction.slowness_values(ids).reshape(state.grid.shape)
    h={eid:x.copied() for eid,x in state.hypotheses.items()};h[events[0].id]=result.hypothesis.copied()
    return evaluate_field(slow,h,events,true_h,truth,masks,solver)


def timed_original_control(state,event,by_id,config,records,folder):
    """Time the same 30 fixed proposals through the original persistent search.

    Input queue preparation is timed separately. The search uses a new solver,
    database and sampler file; none of the archived studies is opened for write.
    """
    folder.mkdir(parents=True,exist_ok=True);start=time.perf_counter()
    study=optuna.create_study(study_name='phase_0',storage=f'sqlite:///{folder/"study.sqlite3"}',
        sampler=optuna.samplers.TPESampler(seed=config['seed'],n_startup_trials=config['search']['startup_trials']),
        direction='minimize')
    for r in records:study.enqueue_trial(r['params'])
    prepared=time.perf_counter()-start
    solver=Eikonal(state.grid,config['solver']);signature=state_id(state)
    start=time.perf_counter();selected=original_search(state,event,by_id,solver,config,folder)
    elapsed=time.perf_counter()-start;replayed=archived_trials(folder)
    if len(replayed)!=len(records):raise RuntimeError('Timed baseline did not evaluate all original proposals')
    for before,after in zip(records,replayed):
        assert before['params']==after['params'] and before['state']==after['state']
        if before['value'] is not None:np.testing.assert_allclose(before['value'],after['value'],rtol=0,atol=1e-12)
    assert state_id(state)==signature
    return dict(search_wall_s=elapsed,input_queue_preparation_wall_s=prepared,
                original_proposals=len(replayed),all_classifications_and_scores_reproduced=True,
                selected_score=selected.score,solver_stats=solver.stats)


def derived_comparison(report):
    """Keep conditional success rates and numerical/control denominators explicit."""
    rows=[]
    for beta in report['betas']:
        phases=[p for case in report['cases'] for p in case['phases'] if p['beta']==beta]
        rows.append(dict(beta=beta,parent_cases_tested=len(phases),
            accepted_improvements=sum(p['stable_improvement_found'] for p in phases),
            attempts=sum(p['attempts'] for p in phases),cycles=sum(p['cyclic_attempts'] for p in phases),
            wall_s=sum(p['wall_s'] for p in phases)))
    report['beta_effectiveness']=rows
    report['cases_with_any_stable_retry']=sum(any(p['stable_attempts'] for p in c['phases']) for c in report['cases'])
    report['cases_with_stable_but_nonimproving_retries']=sum(
        not c['accepted'] and any(p['stable_attempts'] for p in c['phases']) for c in report['cases'])
    accepted=[c for c in report['cases'] if c['accepted']]
    report['ablation']=dict(
        accepted_retry_count=len(accepted),
        selected_new_a_also_stable_at_original_spacetime=sum(c['original_spacetime_with_new_a_control']['stable'] for c in accepted),
        selected_new_a_also_stable_and_improving_at_original_spacetime=sum(
            c['original_spacetime_with_new_a_control']['stable'] and
            c['original_spacetime_with_new_a_control']['score']<c['reference_score'] for c in accepted),
        interpretation='One matched diagnostic per selected rescue. Not a complete independent a-only optimizer comparison.')


def html_report(report,folder):
    def table(headers,rows):
        return '<table><tr>'+''.join('<th>'+html.escape(str(x))+'</th>' for x in headers)+'</tr>'+''.join(
            '<tr>'+''.join('<td>'+html.escape(str(x))+'</td>' for x in row)+'</tr>' for row in rows)+'</table>'
    body=['<!doctype html><html lang="el"><meta charset="utf-8"><title>Επαναδοκιμή χωροχρόνου μετά από κύκλο</title>',
          '<style>body{font:16px/1.5 system-ui;max-width:1300px;margin:32px auto;padding:0 20px}table{border-collapse:collapse;width:100%;margin:24px 0}th,td{border:1px solid #ccd4dd;padding:8px}th{background:#edf4f8}img{max-width:100%}</style>',
          '<h1>Συστολή χωροχρόνου προς την καλύτερη διαθέσιμη σταθερή λύση</h1>',
          '<p>Αυτούσια αναπαραγωγή των 30 αρχικών διανυσμάτων υποψηφίων. Σε επιβεβαιωμένο κύκλο δοκιμάζονται β=0.5,0.25,0.125,0.0625. Κάθε β ορίζει σταθερά XYZ/t0 για νέα αναζήτηση μόνο των δύο a_ray. Τα κοινά voxels διατηρούν τις ίδιες αποθηκευμένες τιμές a. Χωρίς χωρική εξομάλυνση, αλλαγή αρχικών ορίων ή ενημέρωση της κοινής βάσης μεταξύ trials.</p>',
          '<p>Η αναφορά χρησιμοποιεί μόνο πληροφορίες διαθέσιμες μέχρι το συγκεκριμένο trial: την καλύτερη ήδη αποδεκτή λύση του event ή, αν δεν υπάρχει, την προηγούμενη αποθηκευμένη. Δεν χρησιμοποιείται η μελλοντική καλύτερη λύση. Αποδοχή retry μόνο αν είναι σταθερό και μειώνει αυστηρά το κοινό objective των δύο events.</p>']
    s=report['summary']
    body.append(table(['Μέγεθος','Χωρίς retry','Με retry'],[
        ['Αρχικά trials',s['initial_trials'],s['initial_trials']],
        ['Αρχικοί επιβεβαιωμένοι κύκλοι',s['initial_cycles'],s['initial_cycles']],
        ['Αρχικές κυκλικές περιπτώσεις χωρίς αποδεκτή βελτίωση',s['initial_cycles'],s['unresolved_cases']],
        ['Πρόσθετα attempts αναζήτησης a',0,s['extra_a_attempts']],
        ['Κύκλοι στα πρόσθετα attempts','—',s['extra_cycles']],
        ['Χρόνος επίμονης αναζήτησης/εκτέλεσης s',report.get('timed_baseline_control',{}).get('search_wall_s',s['baseline_replay_wall_s']),report['wall_s']]]))
    rows=[]
    for label in ('initial','before','baseline_selected','after'):
        r=report[label];rows.append([label,r['slowness']['common_true_25']['relative_error_percent'],
            r['slowness']['fixed_shared']['relative_error_percent'],r['slowness']['remaining_of_25']['relative_error_percent'],
            r['arrivals']['rmse_ms'],*[e['rmse_ms'] for e in r['events']]])
    body.append(table(['Μοντέλο','Σφάλμα S στα 25 %','Στα 3 κλειδωμένα %','Στα υπόλοιπα 22 %','Συνολικό RMSE ms','Event 0 RMSE ms','Event 1 RMSE ms'],rows))
    rows=[]
    for label in ('baseline_selected','after'):
        for e in report[label]['events']:
            rows.append([label,e['event_id'],e['hypocenter_error_m'],e['absolute_origin_error_ms']])
    body.append(table(['Μοντέλο','Event','Σφάλμα υποκέντρου m','Σφάλμα t0 ms'],rows))
    rows=[]
    for case in report['cases']:
        rows.append([case['parent_trial'],case['anchor_kind'],case['anchor_reference'],case['accepted'],
            case.get('accepted_beta'),case.get('accepted_score'),sum(p['attempts'] for p in case['phases']),
            case['stop_reason']])
    body.append(table(['Αρχικό κυκλικό trial','Τύπος αναφοράς','Αναφορά','Retry αποδεκτό','β','Score s²','Πρόσθετα attempts','Αιτία τερματισμού'],rows))
    rows=[]
    for v in report.get('beta_effectiveness',[]):
        rows.append([v['beta'],v['parent_cases_tested'],v['accepted_improvements'],v['attempts'],v['cycles'],v['wall_s']])
    body.append(table(['β','Περιπτώσεις στις οποίες δοκιμάστηκε','Αποδεκτές βελτιώσεις','Πρόσθετα attempts','Κύκλοι','Χρόνος search s'],rows))
    body.append('<p>Τα μικρότερα β εφαρμόζονται μόνο στις περιπτώσεις που δεν έδωσαν αποδεκτή βελτίωση στα προηγούμενα β. Τα ποσοστά τους είναι υπό συνθήκη, όχι ανεξάρτητο ισότιμο πείραμα σε όλες τις περιπτώσεις.</p>')
    if report.get('cases_with_any_stable_retry') is not None:
        body.append('<p>Περιπτώσεις με τουλάχιστον μία σταθερή πρόσθετη δοκιμή: '+str(report['cases_with_any_stable_retry'])+
                    '. Οι περιπτώσεις που δεν έγιναν αποδεκτές δεν στερούνται απαραίτητα σταθερών λύσεων: μπορεί να μην βελτιώνουν το προηγούμενο καλύτερο objective.</p>')
    if report.get('ablation'):
        ablation=report['ablation']
        body.append('<p>Συμπληρωματικός έλεγχος: τα επιλεγμένα νέα a έδωσαν σταθερή λύση και στον αρχικό προβληματικό χωροχρόνο σε '+
                    str(ablation['selected_new_a_also_stable_at_original_spacetime'])+' από τις '+str(ablation['accepted_retry_count'])+
                    ' αποδεκτές περιπτώσεις. Η βελτίωση αφορά τον συνδυασμό συστολής χωροχρόνου και νέας αναζήτησης a· δεν αποδίδεται ολόκληρη μόνο στον μέσο χωροχρόνο.</p>')
    body.append('<p>Η αρχική συχνότητα κύκλων παραμένει ίδια, επειδή οι 30 αρχικοί υποψήφιοι είναι ακριβώς ίδιοι. Η νέα μέθοδος αντιμετωπίζει τις κυκλικές περιπτώσεις αφού εντοπιστούν. Ο αριθμός μη επιλυμένων περιπτώσεων και οι πρόσθετοι κύκλοι έχουν διαφορετικούς παρονομαστές και αναφέρονται χωριστά.</p>')
    body.append('<p>Εάν σε ένα β δεν βρεθεί σταθερή βελτίωση και εμφανιστούν κύκλοι, ακολουθεί το επόμενο β. Αν όλες οι δοκιμές είναι σταθερές αλλά δεν βελτιώνουν το loss, η περίπτωση τερματίζεται ως μη βελτιούμενη. Ο χρόνος περιλαμβάνει τις πρόσθετες αναζητήσεις και αναφέρεται χωριστά από τους τελικούς διαγνωστικούς ελέγχους.</p>')
    body.append('<p>Η μεταβολή μόνο του t0 δεν αλλάζει το πεδίο Eikonal ή τη γεωμετρία των ακτίνων. Νέα σταθερότητα μπορεί να προκύψει από τη μετατόπιση XYZ ή/και από την αναζήτηση διαφορετικών a_ray. Οι διαγνωστικοί επανέλεγχοι στο αρχικό XYZ/t0 με τα νέα a αναφέρονται στο JSON.</p>')
    if report.get('timed_baseline_control'):
        body.append('<p>Χρονικός έλεγχος: τα ίδια 30 διανύσματα μπήκαν σε νέο study της αρχικής search, με φρέσκο solver, χωρίς retry. Η προετοιμασία της ουράς εισόδου μετρήθηκε χωριστά. Η συνολική νέα εκτέλεση περιλαμβάνει επιπλέον διαγνωστικούς ελέγχους και την αποθήκευση των πρόσθετων studies· το καθαρό άθροισμα των χρόνων search είναι '+str(s['augmented_search_wall_s'])+' s. Μία εκτέλεση ανά μέθοδο, όχι στατιστικό benchmark υλικού.</p>')
    body.append('<img src="retry_outcomes.png" alt="Περιπτώσεις retry και μετρικές"><p><a href="report.json">Αναλυτική αναφορά</a> · <a href="constrained_result.hd5">Επιλεγμένο διαγνωστικό μοντέλο</a></p></html>')
    (folder/'report.html').write_text('\n'.join(body),encoding='utf-8')


def plot_results(report,folder):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,3,figsize=(14,4))
    labels=['Original selected','With retries']
    values=[report['baseline_selected'],report['after']]
    axes[0].bar(labels,[v['slowness']['common_true_25']['relative_error_percent'] for v in values])
    axes[0].axhline(report['initial']['slowness']['common_true_25']['relative_error_percent'],c='black',ls='--',label='Initial reference')
    axes[0].set_ylabel('Relative S error in common 25 voxels (%)');axes[0].legend()
    axes[1].bar(labels,[v['arrivals']['rmse_ms'] for v in values]);axes[1].set_ylabel('All-event arrival RMSE (ms)')
    for case in report['cases']:
        axes[2].scatter(case['parent_trial'],case.get('accepted_beta') or 0,
                        c='tab:green' if case['accepted'] else 'tab:red',s=50)
    axes[2].set_xlabel('Original cyclic trial');axes[2].set_ylabel('Accepted beta (0 = not accepted)')
    fig.tight_layout();fig.savefig(folder/'retry_outcomes.png',dpi=160);plt.close(fig)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--parent',type=Path,default=DEFAULT_PARENT)
    parser.add_argument('--output',type=Path)
    args=parser.parse_args(argv);parent=args.parent.resolve()
    parent_report=json.loads((parent/'report.json').read_text())
    base_source=Path(parent_report['source'])
    original_config=yaml.safe_load((base_source/'configuration.yaml').read_text())
    parent_config=yaml.safe_load((parent/'configuration.yaml').read_text())
    config=deepcopy(parent_config)
    config['spacetime_retry']=dict(beta_sequence=list(BETAS),anchor='best stable available at that point; saved solution if absent',
        acceptance='stable and score strictly below best available; same all-event objective',
        per_beta_max_a_trials=config['search']['local_trials'],stop_at_first_stable_improvement=True)
    config['config_id']=hashlib.sha256(json.dumps({k:v for k,v in config.items() if k!='config_id'},sort_keys=True).encode()).hexdigest()
    folder=args.output or create_run(config,prefix='SPACETIME_RETRY');folder.mkdir(parents=True,exist_ok=True)
    (folder/'configuration.yaml').write_text(yaml.safe_dump(config,sort_keys=False))
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(levelname)s %(message)s',
        handlers=[logging.FileHandler(folder/'retry.log'),logging.StreamHandler()],force=True)
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    start=time.perf_counter();core_before=code_id()
    input_files=[p for root in (parent,base_source) for p in root.rglob('*') if p.is_file()]
    input_hashes={str(p):sha(p) for p in input_files}
    records=archived_trials(parent/'search')
    if len(records)!=30:raise ValueError('Expected the unchanged original 30 trials')
    grid,truth_a,events,true_h=truth_problem(original_config,'smooth')
    original_state,_=load(base_source/'result.hd5',grid,original_config)
    fixed_ids=parent_report['fixed_voxel_ids'];state=FixedSharedState(original_state,config,fixed_ids)
    identity=state_id(state);event=events[0];by_id={e.id:e for e in events}
    solver=Eikonal(grid,config['solver']);truth=grid.minimum+(grid.maximum-grid.minimum)*expit(truth_a)
    masks={}
    with h5py.File(parent/'constrained_result.hd5','r') as h:
        for key,dataset in h['evaluation_masks'].items():masks[key]=dataset[:].astype(bool)
    prior_h={eid:h.copied() for eid,h in state.hypotheses.items()}
    region=bounds(solver,event,config);local=narrowed(region,prior_h[event.id],config,grid)
    report=dict(parent=str(parent),source=str(base_source),output=str(folder),betas=list(BETAS),
        initial=deepcopy(parent_report['initial']),before=deepcopy(parent_report['before']),
        baseline_selected=deepcopy(parent_report['after']),cases=[],original_trial_replay=[],
        fixed_voxel_ids=fixed_ids,fixed_a_values=state.fixed_a[state.fixed_mask].tolist(),
        invariant_checks=invariant_checks(state,events,solver),original_config_id=original_config['config_id'])
    baseline_best=None;best=None;best_reference=None;baseline_wall=0.;retry_wall=0.;baseline_cycles=0
    reference_fallback_score=sum(e['mse_s2'] for e in report['before']['events'])
    fallback_params={sid:state.rays[event.id,sid].contribution for sid in event.stations}
    for record in records:
        number=record['number'];bad_h,bad_params=decode(event,record['params'])
        assert local.contains(bad_h) and region.contains(bad_h)
        row,result=evaluate_proposal(state,event,bad_h,bad_params,by_id,solver,config)
        baseline_wall+=row['wall_s'];row['number']=number
        assert row['stable']==(record['state']=='COMPLETE')
        if row['stable']:
            np.testing.assert_allclose(row['score'],record['value'],rtol=0,atol=1e-12)
            if baseline_best is None or result.score<baseline_best.score:baseline_best=result
            if best is None or result.score<best.score:
                best=result;best_reference=dict(kind='original',trial=number)
        report['original_trial_replay'].append(row)
        assert state_id(state)==identity
        if row['convergence_state']!='cycle':continue
        baseline_cycles+=1
        anchor_h=best.hypothesis.copied() if best else prior_h[event.id].copied()
        anchor_params=dict(best.parameters) if best else dict(fallback_params)
        anchor_score=best.score if best else reference_fallback_score
        case=dict(parent_trial=number,original_cycle_length=row['cycle_length'],bad_spacetime=hypothesis_dict(bad_h),
            anchor_kind='best_stable' if best else 'previous_saved',
            anchor_reference=deepcopy(best_reference),anchor_spacetime=hypothesis_dict(anchor_h),
            anchor_parameters=anchor_params,reference_score=anchor_score,phases=[],accepted=False)
        logging.info('Retry cyclic parent trial=%d anchor=%s score=%.9g',number,case['anchor_reference'] or 'saved',anchor_score)
        for phase,beta in enumerate(BETAS):
            logging.info('Parent %d beta=%g: fixed spacetime, searching two ray scalars',number,beta)
            phase_report,solution=retry_phase(state,event,bad_h,bad_params,anchor_h,anchor_params,anchor_score,
                beta,number,by_id,solver,config,folder/'retries'/f'trial_{number:02d}'/f'beta_{beta:g}',region,local)
            case['phases'].append(phase_report);retry_wall+=phase_report['wall_s']
            if solution is not None:
                assert solution.score<anchor_score
                case.update(accepted=True,accepted_beta=beta,accepted_score=solution.score,
                            stop_reason='stable_strict_improvement',metrics=assess_result(solution,state,events,true_h,truth,masks,solver))
                # Extra diagnostic: do the new a also stabilize the original
                # spacetime? This is not used to select or change any solution.
                control,_=evaluate_proposal(state,event,bad_h,solution.parameters,by_id,solver,config)
                case['original_spacetime_with_new_a_control']=control
                best=solution;best_reference=dict(kind='retry',parent_trial=number,beta=beta,subtrial=phase_report['selected_subtrial'])
                break
            if phase_report['cyclic_attempts']==0:
                case['stop_reason']='stable_but_not_improving_no_cycle';break
        if not case['accepted']:
            case.setdefault('stop_reason','beta_schedule_exhausted')
        report['cases'].append(case)
        (folder/'progress.json').write_text(json.dumps(report,indent=2))
    if best is None or baseline_best is None:raise RuntimeError('No stable solution found')
    assert best.score<=baseline_best.score
    np.testing.assert_allclose(baseline_best.score,parent_report['selected']['score'],rtol=0,atol=1e-12)
    report['baseline_replay_metrics']=assess_result(baseline_best,state,events,true_h,truth,masks,solver)
    report['after']=assess_result(best,state,events,true_h,truth,masks,solver)
    report['selected']=dict(reference=best_reference,xyz=best.hypothesis.xyz.tolist(),t0=best.hypothesis.t0,
                            parameters=best.parameters,score=best.score,losses=best.losses,geometry_passes=best.geometry_passes)
    phases=[p for c in report['cases'] for p in c['phases']]
    report['summary']=dict(initial_trials=len(records),initial_cycles=baseline_cycles,
        initial_cycle_percent=100*baseline_cycles/len(records),rescued_cases=sum(c['accepted'] for c in report['cases']),
        unresolved_cases=sum(not c['accepted'] for c in report['cases']),
        unresolved_percent_of_original_30=100*sum(not c['accepted'] for c in report['cases'])/len(records),
        extra_a_attempts=sum(p['attempts'] for p in phases),extra_cycles=sum(p['cyclic_attempts'] for p in phases),
        extra_budget_exhausted=sum(p['budget_exhausted_attempts'] for p in phases),
        baseline_replay_wall_s=baseline_wall,retry_search_wall_s=retry_wall,augmented_search_wall_s=baseline_wall+retry_wall)
    ids=np.arange(state.a.size);a=best.transaction.overlay_a(ids).reshape(grid.shape)
    slow=best.transaction.slowness_values(ids).reshape(grid.shape)
    np.testing.assert_array_equal(a[state.fixed_mask],state.fixed_a[state.fixed_mask])
    full=solver.solve(slow,best.hypothesis.xyz,force_full=True)
    np.testing.assert_allclose(full.times,best.field.times,rtol=0,atol=1e-10)
    report['max_fixed_a_change']=float(np.max(abs(a[state.fixed_mask]-state.fixed_a[state.fixed_mask])))
    report['max_full_eikonal_difference_s']=float(np.max(abs(full.times-best.field.times)))
    report['base_unchanged']=state_id(state)==identity
    report['input_files_unchanged']=all(sha(Path(p))==digest for p,digest in input_hashes.items())
    report['production_code_unchanged']=code_id()==core_before
    report['input_sha256']=input_hashes
    assert report['base_unchanged'] and report['input_files_unchanged'] and report['production_code_unchanged']
    report['wall_s']=time.perf_counter()-start
    derived_comparison(report)
    export_result(folder,state,best,slow,a,truth,masks,config,report,events)
    report['timed_baseline_control']=timed_original_control(state,event,by_id,config,records,folder/'baseline_timed_control')
    (folder/'report.json').write_text(json.dumps(report,indent=2))
    plot_results(report,folder);html_report(report,folder)
    shutil.copyfile(__file__,folder/'retry_oscillatory_spacetime.py')
    print(folder/'report.html',flush=True)
    return 0


if __name__=='__main__':raise SystemExit(main())
