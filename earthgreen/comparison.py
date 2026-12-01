"""Equal-budget strategy experiments, isolated from the managed production stages."""
from copy import deepcopy
from datetime import datetime
import json
from pathlib import Path
import threading

import numpy as np
import yaml

from .configuration import read_settings, write_settings
from .strategy import strategy_config
from .architecture import load_problem


def compare(run, weights, *, include_test=False):
    """Use identical training-only data, initialization, lambdas and total epochs.

    Test access requires a completed, frozen production selection and final fit.
    It occurs only after both comparison fits have completed.
    """
    from .runs import TrainingRun
    from .workflow import (load_event_splits, load_rays, velocity_slowness, resolve_device,
                           prepare_observations, fit, evaluate_test, write_json, selected_beta)
    if len(weights)!=2 or not np.isfinite(weights).all() or min(weights)<0:
        raise ValueError('Comparison requires two finite, nonnegative lambda values')
    with run.lock():
        run=TrainingRun(run.path)
        context=run.context()
        settings=deepcopy(run.settings)
        if include_test:
            if not run.statuses()['validation']['valid']:
                raise ValueError('Test requires completed Optuna selection, final training and validation')
            best=json.loads((run.path/'optuna/best.json').read_text())
            if tuple(weights)!=(best['lambda1'],best['lambda2']):
                raise ValueError('Test comparison must use the frozen selected lambda values')
        schedule=strategy_config(settings)
        total=sum(row['epochs'] for row in schedule['stages'])
        settings['optuna']['epochs']=total
        settings['optuna']['early_stopping_patience']=0
        settings['final_training']=dict(include_validation=False)
        splits=load_event_splits(run.input_file)
        device=resolve_device(settings['device'])
        rays,ids,xyz,edges,geometry=load_problem(run.input_file,splits['training']+splits['validation'],run.velocity_config,settings)
        profiles,velocity=velocity_slowness(run.velocity_config,xyz[:,2])
        groups,tensors=prepare_observations(rays,splits['training']+splits['validation'],device)
        train={key:groups[key] for key in splits['training']}
        valid={key:groups[key] for key in splits['validation']}
        output=run.path/'comparisons'/datetime.now().astimezone().strftime('%Y-%m-%d_%H-%M-%S_%f')
        output.mkdir(parents=True)
        write_json(output/'design.json',dict(context=context,seed=settings['seed'],lambda1=weights[0],lambda2=weights[1],
            total_epochs=total,training_events=splits['training'],validation_events=splits['validation'],
            test_requested=include_test,early_stopping=False,full_band=[.5,30.]))
        rows=[]
        for name in ('standard','frequency_continuation'):
            local=deepcopy(settings);local['training_strategy']=deepcopy(schedule);local['training_strategy']['name']=name
            folder=output/name
            _,history,_,_=fit('comparison_'+name,folder,train,tensors,profiles,(ids,xyz,edges),local,device,total,
                              tuple(weights),validation=valid,select_best=False,geometry=geometry,beta_initial=selected_beta(run.path,local))
            write_settings(folder,local)
            last=history[-1]
            rows.append(dict(strategy=name,epochs=total,training_full_cross=last['full_cross'],
                             validation_full_cross=last['validation_cross']))
        with np.load(output/'standard/initial_state.npz') as first, np.load(output/'frequency_continuation/initial_state.npz') as second:
            np.testing.assert_array_equal(first['a'],second['a'])
            if 'beta' in first:np.testing.assert_array_equal(first['beta'],second['beta'])
        if include_test:
            for row in rows:
                folder=output/row['strategy']
                evaluate_test(run.input_file,output,splits['test'],run.velocity_config,velocity,device,
                              training_folder=folder,test_folder=folder/'test',settings=settings)
                row['test_full_cross']=json.loads((folder/'test/test.json').read_text())['cross_mean']
        if context!=run.context():raise ValueError('Comparison data, configuration or code changed during execution')
        write_json(output/'comparison.json',rows)
        import csv
        with (output/'comparison.csv').open('w') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
        return output


def comparison_dialog(app):
    from tkinter import Toplevel, StringVar, BooleanVar, messagebox, ttk
    window=Toplevel(app.root);window.title('Controlled strategy comparison')
    window.transient(app.root);window.grab_set()
    values=[1.,.1]
    try:
        best=json.loads((app.run.path/'optuna/best.json').read_text())
        values=[best['lambda1'],best['lambda2']]
    except (OSError,ValueError,KeyError):pass
    variables=[StringVar(value=str(value)) for value in values]
    for index,(title,var) in enumerate(zip(('lambda1','lambda2'),variables)):
        ttk.Label(window,text=title).grid(row=index,column=0,padx=10,pady=8)
        ttk.Entry(window,textvariable=var).grid(row=index,column=1,padx=10)
    total=sum(row['epochs'] for row in strategy_config(app.run.settings)['stages'])
    ttk.Label(window,text=f'Each strategy: {total} epochs; no early stopping.\nBudget comes from the five saved substage epoch counts.\nSame training split, seed, optimizer and fixed lambdas.\nBoth fits run to completion before any optional test evaluation.',wraplength=500).grid(row=2,column=0,columnspan=2,padx=10,pady=10)
    test=BooleanVar(value=False)
    ttk.Checkbutton(window,text='Evaluate test after both fits (requires valid final Validation)',variable=test).grid(row=3,column=0,columnspan=2,padx=10)
    def start():
        try:
            weights=tuple(float(var.get()) for var in variables)
            if not np.isfinite(weights).all() or min(weights)<0:raise ValueError('Use finite nonnegative lambdas')
            if read_settings(app.run.path)!=yaml.safe_load(app.editor.get('1.0','end')):
                raise ValueError('Save configuration changes first')
        except (ValueError,TypeError,yaml.YAMLError) as exc:
            messagebox.showerror('Comparison',str(exc),parent=window);return
        selected=app.run;include_test=test.get();window.destroy();app.set_busy(True)
        app.tabs.select(app.live_tab)
        app.message.set('Running equal-budget comparison. Results are saved under comparisons/.')
        def worker():
            try:
                from .workflow import progress_sink
                with progress_sink(app.progress_events.put):
                    output=compare(selected,weights,include_test=include_test)
                app.messages.put((True,'Comparison saved: '+str(output)))
            except BaseException as exc:app.messages.put((False,str(exc)))
        threading.Thread(target=worker,daemon=False).start()
    ttk.Button(window,text='Run both strategies',command=start).grid(row=4,column=0,columnspan=2,pady=15)
