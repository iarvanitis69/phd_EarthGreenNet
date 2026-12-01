"""Pilot-only, fixed-initialization beta grid; no optimizer or backpropagation."""
import csv
import json
from pathlib import Path

import optuna
import torch

from .dispersion import beta_grid,dispersion_settings
from .strategy import observation_count
from .tune import evaluate


def search_beta(folder,model,groups,tensors,settings,prior_indices,log):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=False)
    values=beta_grid(settings);options=dispersion_settings(settings)
    initial={key:value.detach().clone() for key,value in model.state_dict().items() if key!='beta'}
    for parameter in model.parameters():parameter.requires_grad_(False)
    model.eval()
    study=optuna.create_study(study_name='pilot_beta_grid',direction='minimize',
        sampler=optuna.samplers.GridSampler({'beta':values},seed=settings['seed']),
        storage='sqlite:///'+str(folder/'study.sqlite3'))
    records=[]
    @torch.no_grad()
    def evaluate_beta(beta):
        model.beta.copy_(model.beta.new_tensor(beta))
        cross=evaluate(model,groups,tensors)['cross_mean']
        spatial,prior=model.regularization(prior_indices=prior_indices)
        if any(not torch.equal(value,model.state_dict()[key]) for key,value in initial.items()):
            raise RuntimeError('Beta search changed the fixed voxel initialization or physical profiles')
        return dict(beta=beta,cross=cross,spatial=float(spatial),prior=float(prior))
    def objective(trial):
        beta=trial.suggest_categorical('beta',values)
        record=evaluate_beta(beta);record['trial']=trial.number
        for key in ('spatial','prior'):trial.set_user_attr(key,record[key])
        records.append(record)
        with (folder/'history.jsonl').open('a') as stream:stream.write(json.dumps(record,allow_nan=False)+'\n')
        log('pilot_beta_search',**record,trials=len(values))
        return record['cross']
    study.optimize(objective,n_trials=len(values))
    if len(records)!=len(values) or len({row['beta'] for row in records})!=len(values):
        raise RuntimeError('Beta grid did not evaluate each configured point exactly once')
    ordered=sorted(records,key=lambda row:row['beta'])
    baseline=next((row for row in records if row['beta']==0.),None)
    if baseline is None:baseline=evaluate_beta(0.)
    best=min(records,key=lambda row:(row['cross'],row['beta']))
    summary=dict(beta_best=best['beta'],best_cross=best['cross'],baseline_cross_beta_zero=baseline['cross'],
        reduction_percent=100*(baseline['cross']-best['cross'])/baseline['cross'] if baseline['cross'] else 0.,
        trials=len(records),pilot_event_ids=sorted(groups),observations=observation_count(groups),
        reference_frequency_hz=options['reference_frequency_hz'],regularization_frequency_hz=options['reference_frequency_hz'],
        objective='cross-loss mean only; fixed initialized a0; pilot observations only')
    (folder/'best.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    with (folder/'trials.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=['trial','beta','cross','spatial','prior']);writer.writeheader();writer.writerows(ordered)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(7,4),constrained_layout=True)
    ax.plot([row['beta'] for row in ordered],[row['cross'] for row in ordered],'.-')
    ax.scatter([best['beta']],[best['cross']],label=f"Best beta={best['beta']:g}",zorder=3)
    ax.set(xlabel='Beta',ylabel='Pilot mean cross-loss',title=f"Reduction from beta=0: {summary['reduction_percent']:.4g}%")
    ax.grid(alpha=.2);ax.legend();fig.savefig(folder/'cross_vs_beta.png',dpi=150);plt.close(fig)
    log('pilot_beta_search',status='complete',**summary)
    return best['beta']
