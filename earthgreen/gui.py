"""Desktop selection of preprocessing data and managed neural-network runs."""
import argparse
import json
from pathlib import Path
import queue
import threading
import time
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from tkinter.scrolledtext import ScrolledText

import yaml

from .runs import STEPS, TrainingRun, create_run, delete_run, discover_preprocessing, training_runs, run_prefix
from .progress import optuna_progress
from .control import request_stop
from .configuration import config_path, read_settings
from .strategy import default_strategy, strategy_config
from .architecture import architecture_name
from .dispersion import dispersion_settings

LABELS = dict(pilot='Pilot Training', optuna='Optuna', training='Training', validation='Validation', test='Test')


def lambda_results(path, statuses):
    """Show only results that still belong to a valid completed stage."""
    result = {}
    for step, relative in (('pilot', 'pilot_training/search_ranges.json'), ('optuna', 'optuna/best.json')):
        status = statuses[step]
        if not status['valid']:
            result[step] = f"Not available ({status['status']})."
            continue
        try:
            data = json.loads((path/relative).read_text(encoding='utf-8'))
            if step == 'pilot':
                result[step] = '\n'.join(
                    f"{key}: [{data[key]['bounds'][0]:.6g}, {data[key]['bounds'][1]:.6g}]"
                    for key in ('lambda1', 'lambda2'))
            else:
                result[step] = (f"lambda1: {data['lambda1']:.6g}    lambda2: {data['lambda2']:.6g}\n"
                                f"Trial: {data['best_trial']}    Epoch: {data['best_epoch']}    "
                                f"Validation cross: {data['best_validation_cross']:.6g}")
        except (OSError, ValueError, KeyError, TypeError, IndexError):
            result[step] = 'Cannot read valid results. Check the saved result file.'
    return result


def progress_line(record):
    """Compact human-readable output shared by every training stage."""
    parts = [str(record['stage'])]
    if 'status' in record:
        parts.append(str(record['status']))
    if 'epoch' in record:
        epoch = str(record['epoch'])
        if 'max_epochs' in record:
            epoch += '/' + str(record['max_epochs'])
        parts.append('Epoch ' + epoch)
    if 'frequency_substage' in record:
        parts.append(f"Substage {record['frequency_substage']} ({record['low_hz']:g}-{record['high_hz']:g} Hz)")
    for key, label in (('cross','cross active'), ('full_cross','cross full'),
                       ('validation_active_cross','val active'), ('validation_cross','val full'),
                       ('best_validation_cross','best val full'), ('beta','beta'),
                       ('beta_best','beta best'), ('best_cross','best cross'), ('reduction_percent','reduction %'),
                       ('total','total'), ('cross_mean','cross mean'), ('lr','lr')):
        if key in record:
            parts.append(f'{label}={record[key]:.7g}')
    if 'observations' in record:
        count = str(record['observations'])
        if 'full_observations' in record:
            count += '/' + str(record['full_observations'])
        parts.append('N=' + count)
    for key in ('trial', 'trials', 'best_epoch', 'patience', 'epochs', 'next_epoch', 'events', 'samples'):
        if record.get(key) is not None:
            parts.append(f'{key}={record[key]}')
    for key in ('requested_device', 'device', 'solver'):
        if key in record:
            parts.append(f'{key}={record[key]}')
    return ' | '.join(parts)


class Application:
    def __init__(self, root, base, template):
        self.root, self.base, self.template = root, Path(base), Path(template)
        self.run = None
        self.busy = False
        self.messages = queue.Queue()
        self.progress_events = queue.Queue()
        self.progress_updated = 0.
        root.title('EarthGreen-Net - Training Runs')
        root.geometry('1200x850')
        root.protocol('WM_DELETE_WINDOW', self.close)
        top = ttk.Frame(root, padding=10)
        top.pack(fill='x')
        self.base_text = tk.StringVar(value=str(self.base))
        ttk.Label(top, text='Preprocessing BASE_DIR:').pack(side='left')
        ttk.Label(top, textvariable=self.base_text).pack(side='left', padx=8)
        self.base_button = ttk.Button(top, text='Browse base folder...', command=self.browse)
        self.base_button.pack(side='right')
        body = ttk.Panedwindow(root, orient='horizontal')
        body.pack(fill='both', expand=True, padx=10)
        left, right = ttk.Frame(body, padding=8), ttk.Frame(body, padding=8)
        body.add(left, weight=1); body.add(right, weight=2)
        ttk.Label(left, text='1. Preprocessing Run').pack(anchor='w')
        self.preprocess = tk.Listbox(left, height=5, exportselection=False)
        self.preprocess.pack(fill='both', expand=True)
        self.preprocess.bind('<<ListboxSelect>>', self.select_preprocessing)
        self.refresh_button = ttk.Button(left, text='Refresh list', command=self.refresh_preprocessing)
        self.refresh_button.pack(fill='x', pady=5)
        ttk.Label(left, text='2. Neural Network Training Run').pack(anchor='w')
        self.training = tk.Listbox(left, height=5, exportselection=False)
        self.training.pack(fill='both', expand=True)
        self.training.bind('<<ListboxSelect>>', self.select_training)
        self.training.bind('<Double-Button-1>', lambda _: self.open_selected())
        run_actions = ttk.Frame(left)
        run_actions.pack(fill='x', pady=5)
        self.create_button = ttk.Button(run_actions, text='Create', command=self.create_selected, state='disabled')
        self.create_button.pack(side='left', fill='x', expand=True)
        self.open_button = ttk.Button(run_actions, text='Open', command=self.open_selected, state='disabled')
        self.open_button.pack(side='left', fill='x', expand=True, padx=4)
        self.delete_button = ttk.Button(run_actions, text='Delete', command=self.delete_selected, state='disabled')
        self.delete_button.pack(side='left', fill='x', expand=True)
        self.run_text = tk.StringVar(value='Select a preprocessing run, then a Training Run.')
        ttk.Label(right, textvariable=self.run_text, wraplength=620).pack(anchor='w', pady=5)
        self.step_labels, self.buttons = {}, {}
        for step in STEPS:
            row = ttk.Frame(right)
            row.pack(fill='x', pady=5)
            ttk.Label(row, text=LABELS[step], width=22).pack(side='left')
            value = tk.StringVar(value='-'); self.step_labels[step] = value
            ttk.Label(row, textvariable=value).pack(side='left', padx=6)
            button = ttk.Button(row, text='Run', command=lambda key=step: self.execute(key), state='disabled')
            button.pack(side='right'); self.buttons[step] = button
        results_frame = ttk.LabelFrame(left, text='Lambda results of selected Training Run', padding=8)
        results_frame.pack(fill='x', pady=8)
        self.lambda_text = {}
        for key, title in (('pilot', 'Pilot search ranges'), ('optuna', 'Optuna best values')):
            ttk.Label(results_frame, text=title).pack(anchor='w', pady=(4, 2))
            value = tk.StringVar(value='Select a Training Run.')
            self.lambda_text[key] = value
            ttk.Label(results_frame, textvariable=value, wraplength=430).pack(anchor='w')
        progress_frame = ttk.LabelFrame(left, text='Live Optuna progress', padding=8)
        progress_frame.pack(fill='both', expand=True, pady=5)
        self.stop_button = ttk.Button(progress_frame, text='Stop Optuna', command=self.stop_optuna, state='disabled')
        self.stop_button.pack(anchor='e', pady=(0, 4))
        self.resume_button = ttk.Button(progress_frame, text='Resume Optuna',
                                        command=lambda: self.execute('optuna', resume=True), state='disabled')
        self.resume_button.pack(anchor='e', pady=(0, 4))
        self.progress_text = tk.StringVar(value='Select a Training Run.')
        ttk.Label(progress_frame, textvariable=self.progress_text, wraplength=430).pack(anchor='w')
        self.epoch_bar = ttk.Progressbar(progress_frame, mode='determinate')
        self.epoch_bar.pack(fill='x', pady=5)
        self.early_stopping_text = tk.StringVar(value='')
        ttk.Label(progress_frame, textvariable=self.early_stopping_text, wraplength=430).pack(anchor='w')
        table_frame = ttk.Frame(progress_frame)
        table_frame.pack(fill='both', expand=True, pady=5)
        columns = ('trial', 'epoch', 'validation', 'best', 'stop')
        self.progress_table = ttk.Treeview(table_frame, columns=columns, show='headings', height=4)
        for column, title, width in zip(columns, ('Trial', 'Epoch', 'Val. cross', 'Best epoch', 'Status'), (45, 50, 90, 75, 135)):
            self.progress_table.heading(column, text=title)
            self.progress_table.column(column, width=width, minwidth=40)
        scroll = ttk.Scrollbar(table_frame, orient='vertical', command=self.progress_table.yview)
        self.progress_table.configure(yscrollcommand=scroll.set)
        scroll.pack(side='right', fill='y')
        self.progress_table.pack(fill='both', expand=True)
        tabs = self.tabs = ttk.Notebook(right)
        tabs.pack(fill='both', expand=True, pady=8)
        strategy_tab, nn_tab, pre_tab = (ttk.Frame(tabs, padding=8) for _ in range(3))
        tabs.add(strategy_tab, text='Model / Training Strategy')
        tabs.add(nn_tab, text='NN configuration YAML')
        tabs.add(pre_tab, text='Preprocessing YAML')
        self.live_tab = ttk.Frame(tabs, padding=8)
        tabs.add(self.live_tab, text='Live execution')
        ttk.Label(self.live_tab, text='Live progress: Pilot, Optuna, Training, Validation, Test and comparisons.').pack(anchor='w')
        self.live_output = ScrolledText(self.live_tab, height=20, wrap='word', state='disabled')
        self.live_output.pack(fill='both', expand=True, pady=5)
        self.strategy_name = tk.StringVar(value='Standard Training')
        self.strategy_buttons = []
        for label in ('Standard Training', 'Frequency Continuation Training', 'FNN with Eikonal Solver'):
            button = ttk.Radiobutton(strategy_tab, text=label, variable=self.strategy_name,
                                     value=label, command=self.apply_strategy)
            button.pack(anchor='w', pady=4)
            self.strategy_buttons.append(button)
        self.dispersion_enabled=tk.BooleanVar(value=False)
        self.dispersion_checkbox=ttk.Checkbutton(strategy_tab,
            text='Enable frequency-dependent slowness (β)',variable=self.dispersion_enabled,command=self.apply_strategy)
        self.dispersion_checkbox.pack(anchor='w',pady=6)
        device_frame=ttk.Frame(strategy_tab);device_frame.pack(fill='x',pady=6)
        ttk.Label(device_frame,text='Execution device:').pack(side='left')
        self.device_choice=tk.StringVar(value='CPU');self.device_requested='cpu';self.device_buttons=[]
        for name in ('CPU','GPU'):
            button=ttk.Radiobutton(device_frame,text=name,value=name,variable=self.device_choice,command=self.apply_device)
            button.pack(side='left',padx=8);self.device_buttons.append(button)
        ttk.Label(device_frame,text='Applies to the next execution after Save.').pack(side='left')
        ttk.Label(strategy_tab, text='Continuation schedule (each fit keeps its parameters between substages)').pack(anchor='w')
        schedule = ttk.Frame(strategy_tab); schedule.pack(fill='x', pady=8)
        for column, title in enumerate(('Stage', 'Low Hz', 'High Hz', 'Pilot epochs', 'Optuna / Training epochs')):
            ttk.Label(schedule, text=title).grid(row=0, column=column, padx=4)
        self.strategy_rows, self.strategy_widgets = [], []
        for index, row in enumerate(default_strategy()['stages'], 1):
            ttk.Label(schedule, text=str(index)).grid(row=index, column=0)
            variables = []
            for column, key in enumerate(('low_hz', 'high_hz', 'pilot_epochs', 'epochs'), 1):
                variable=tk.StringVar(value=str(row[key])); variables.append(variable)
                widget=ttk.Entry(schedule, textvariable=variable, width=10)
                widget.grid(row=index, column=column, padx=4, pady=3); self.strategy_widgets.append(widget)
            self.strategy_rows.append(variables)
        self.apply_strategy_button = ttk.Button(strategy_tab, text='Apply strategy to configuration', command=self.apply_strategy)
        self.apply_strategy_button.pack(anchor='w', pady=8)
        ttk.Label(strategy_tab, wraplength=600, text='Apply, then Save configuration. Full-band evaluation: 0.5-30 Hz every epoch. Continuation early stopping and best-checkpoint selection use only the last substage. Final training replays the selected schedule through the best epoch.').pack(anchor='w')
        self.compare_button = ttk.Button(strategy_tab, text='Controlled strategy comparison...', command=self.compare_strategies)
        self.compare_button.pack(anchor='w', pady=12)
        preprocessing_frame = ttk.LabelFrame(pre_tab, text='Preprocessing configuration (read-only)', padding=6)
        preprocessing_frame.pack(fill='both', expand=True, pady=(12, 3))
        self.preprocessing_config_path = tk.StringVar(value='Select a preprocessing run.')
        ttk.Label(preprocessing_frame, textvariable=self.preprocessing_config_path, wraplength=620).pack(anchor='w')
        self.preprocessing_editor = ScrolledText(preprocessing_frame, height=10, wrap='none', state='disabled')
        self.preprocessing_editor.pack(fill='both', expand=True)
        ttk.Label(nn_tab, text='Selected Training Run: configuration.yaml').pack(anchor='w', pady=(12, 3))
        self.editor = ScrolledText(nn_tab, height=12, wrap='none')
        self.editor.pack(fill='both', expand=True)
        self.save_button = ttk.Button(right, text='Save configuration', command=self.save_config, state='disabled')
        self.save_button.pack(anchor='e', pady=5)
        self.message = tk.StringVar(value='')
        ttk.Label(root, textvariable=self.message, wraplength=1000, padding=10).pack(fill='x')
        self.load_strategy(read_settings(self.template))
        root.after(100, self.refresh_preprocessing)
        root.after(200, self.poll)

    def load_strategy(self, settings):
        value = strategy_config(settings)
        self.dispersion_enabled.set(dispersion_settings(settings)['enabled'])
        self.device_requested=settings['device']
        self.device_choice.set('GPU' if str(settings['device']).startswith(('cuda','gpu')) else 'CPU')
        self.strategy_name.set('FNN with Eikonal Solver' if architecture_name(settings)=='eikonal' else ('Standard Training' if value['name']=='standard' else 'Frequency Continuation Training'))
        for variables, row in zip(self.strategy_rows, value['stages']):
            for variable, key in zip(variables, ('low_hz','high_hz','pilot_epochs','epochs')):
                variable.set(str(row[key]))

    def selected_settings(self):
        text = self.editor.get('1.0','end').strip()
        value = yaml.safe_load(text) if text else read_settings(self.template)
        if not isinstance(value,dict):
            raise ValueError('Configuration must be a mapping')
        schedule=[]
        for variables in self.strategy_rows:
            low,high,pilot,epochs=(variable.get() for variable in variables)
            schedule.append(dict(low_hz=float(low),high_hz=float(high),pilot_epochs=int(pilot),epochs=int(epochs)))
        eikonal=self.strategy_name.get()=='FNN with Eikonal Solver'
        value['architecture']='eikonal' if eikonal else 'fnn'
        name=value.get('training_strategy',{}).get('name','standard') if eikonal else ('standard' if self.strategy_name.get()=='Standard Training' else 'frequency_continuation')
        value['training_strategy']=dict(name=name,full_band=[.5,30.],stages=schedule)
        if eikonal:value.setdefault('eikonal',dict(geometry_archive='boundaries.hd5'))
        strategy_config(value)
        dispersion=dispersion_settings(value);dispersion['enabled']=self.dispersion_enabled.get()
        value['frequency_dependent_slowness']=dispersion
        value['device']=self.device_requested
        value.setdefault('final_training', dict(include_validation=False))
        return value

    def apply_strategy(self):
        if self.busy: return
        try:
            value = self.selected_settings()
            self.editor.delete('1.0','end'); self.editor.insert('1.0',yaml.safe_dump(value,sort_keys=False))
            if self.run is None:
                self.message.set(f'New runs will use {run_prefix(value)}<date>_<time>. Click Create.')
            else:
                self.message.set('Strategy applied to the editor. Save for this run, or Create for a separate run.')
        except (ValueError, TypeError, KeyError, yaml.YAMLError) as exc:
            messagebox.showerror('Training Strategy',str(exc),parent=self.root)

    def apply_device(self):
        if self.busy or (self.run is not None and self.run.is_running()):
            if self.run is not None:self.load_strategy(self.run.settings)
            return
        previous=self.device_requested
        try:
            from .__main__ import resolve_device
            requested='cuda' if self.device_choice.get()=='GPU' else 'cpu'
            resolve_device(requested)
            self.device_requested=requested
            self.apply_strategy()
        except ValueError as exc:
            self.device_requested=previous
            self.device_choice.set('GPU' if str(previous).startswith(('cuda','gpu')) else 'CPU')
            messagebox.showerror('Execution device',str(exc),parent=self.root)

    def compare_strategies(self):
        if self.busy or self.run is None: return
        from .comparison import comparison_dialog
        comparison_dialog(self)

    def browse(self):
        if self.busy: return
        value = filedialog.askdirectory(title='Preprocessing BASE_DIR', initialdir=self.base, parent=self.root)
        if value:
            self.base = Path(value); self.base_text.set(value)
            self.refresh_preprocessing()

    def refresh_preprocessing(self):
        if self.busy: return
        self.message.set('Checking available tensor_data.hd5 files...')
        self.root.update_idletasks()
        try:
            paths = discover_preprocessing(self.base)
        except OSError as exc:
            messagebox.showerror('Preprocessing', str(exc), parent=self.root); return
        self.preprocessing_paths = paths
        self.preprocess.delete(0, 'end'); self.training.delete(0, 'end')
        self.selected_preprocessing = None
        self.training_paths = []
        self.create_button.configure(state='disabled'); self.open_button.configure(state='disabled')
        self.show_preprocessing_configuration(None)
        self.clear_run()
        for path in paths: self.preprocess.insert('end', path.name)
        self.message.set(f'{len(paths)} valid preprocessing runs. Training has not started.')

    def clear_run(self):
        self.run = None; self.run_text.set('Select a Training Run or a model for a new run.')
        self.delete_button.configure(state='disabled')
        self.open_button.configure(state='disabled')
        for button in self.device_buttons:button.configure(state='disabled' if self.busy else 'normal')
        self.editor.delete('1.0', 'end'); self.save_button.configure(state='disabled')
        for button in self.buttons.values(): button.configure(state='disabled')
        for value in self.step_labels.values(): value.set('-')
        for value in self.lambda_text.values(): value.set('Select a Training Run.')
        self.progress_text.set('Select a Training Run.')
        self.early_stopping_text.set('')
        self.epoch_bar.configure(value=0)
        self.stop_button.configure(state='disabled', text='Stop Optuna')
        self.resume_button.configure(state='disabled')
        self.progress_table.delete(*self.progress_table.get_children())

        self.clear_live_output()

    def clear_live_output(self):
        self.live_output.configure(state='normal')
        self.live_output.delete('1.0', 'end')
        self.live_output.configure(state='disabled')
        while True:
            try:
                self.progress_events.get_nowait()
            except queue.Empty:
                break

    def select_preprocessing(self, _=None):
        if self.busy: return
        selected = self.preprocess.curselection()
        if not selected: return
        self.selected_preprocessing = self.preprocessing_paths[selected[0]]
        self.show_preprocessing_configuration(self.selected_preprocessing)
        self.training_paths = training_runs(self.selected_preprocessing)
        self.training.delete(0, 'end')
        for path in self.training_paths: self.training.insert('end', path.name)
        self.clear_run()
        self.create_button.configure(state='normal')
        self.open_button.configure(state='disabled')

    def show_preprocessing_configuration(self, directory):
        self.preprocessing_editor.configure(state='normal')
        self.preprocessing_editor.delete('1.0', 'end')
        self.preprocessing_config_path.set('Select a preprocessing run.')
        if directory is not None:
            path = directory/'configuration.yaml'
            if not path.is_file():
                path = directory/'config.yaml'
            self.preprocessing_config_path.set(str(path))
            try:
                content = path.read_text(encoding='utf-8')
            except OSError as exc:
                content = f'Cannot read configuration: {exc}'
            self.preprocessing_editor.insert('1.0', content)
        self.preprocessing_editor.configure(state='disabled')

    def select_training(self, _=None):
        if self.busy: return
        selected = self.training.curselection()
        if not selected: return
        if self.run is None or self.run.path != self.training_paths[selected[0]]:
            self.open_selected()

    def create_selected(self):
        if self.busy or not getattr(self,'selected_preprocessing',None): return
        try:
            value = self.selected_settings()
            path = create_run(self.selected_preprocessing,self.template,settings=value)
            self.training_paths=training_runs(self.selected_preprocessing)
            self.training.delete(0,'end')
            for candidate in self.training_paths:self.training.insert('end',candidate.name)
            self.training.selection_set(self.training_paths.index(path))
            self.open_selected()
        except (OSError,ValueError,KeyError,TypeError,yaml.YAMLError) as exc:
            messagebox.showerror('Create Training Run',str(exc),parent=self.root)

    def delete_selected(self):
        if self.busy: return
        selected=self.training.curselection()
        if not selected:return
        path=self.training_paths[selected[0]]
        if not messagebox.askyesno('Delete Training Run',
                f'Delete this Training Run and all its results?\n\n{path}\n\nThis cannot be undone. The preprocessing input will be kept.',parent=self.root):return
        try:
            delete_run(self.selected_preprocessing,path)
            self.training_paths=training_runs(self.selected_preprocessing)
            self.training.delete(0,'end')
            for candidate in self.training_paths:self.training.insert('end',candidate.name)
            self.clear_run()
            self.open_button.configure(state='disabled')
            self.message.set(f'Deleted Training Run: {path.name}')
        except (OSError,ValueError,KeyError,TypeError) as exc:
            messagebox.showerror('Delete Training Run',str(exc),parent=self.root)

    def open_selected(self):
        if self.busy: return
        selected = self.training.curselection()
        if not selected: return
        try:
            path = self.training_paths[selected[0]]
            if self.run is None or self.run.path != path:
                self.clear_live_output()
            self.run = TrainingRun(path)
            self.delete_button.configure(state='normal')
            self.open_button.configure(state='normal')
            self.run_text.set(str(path))
            self.editor.delete('1.0', 'end')
            self.editor.insert('1.0', yaml.safe_dump(self.run.settings, sort_keys=False))
            self.load_strategy(self.run.settings)
            self.save_button.configure(state='normal')
            self.refresh_status()
            self.message.set('Run opened. Select a step to execute. Validation is evaluated during fitting and in a separate final stage.')
        except (OSError, ValueError, KeyError) as exc:
            messagebox.showerror('Training Run', str(exc), parent=self.root)

    def refresh_status(self):
        if self.run is None: return
        self.run = TrainingRun(self.run.path)
        statuses = self.run.statuses()
        device_state='disabled' if self.busy or self.run.is_running() else 'normal'
        for button in self.device_buttons:button.configure(state=device_state)
        for key, status in statuses.items():
            self.step_labels[key].set(status['status'])
            self.buttons[key].configure(state='normal' if status['runnable'] and not self.busy else 'disabled',
                                       text='Run' if status['status']=='pending' else 'Run again')
        for key, text in lambda_results(self.run.path, statuses).items():
            self.lambda_text[key].set(text)
        self.refresh_progress()

    def refresh_progress(self):
        if self.run is None: return
        device_state='disabled' if self.busy or self.run.is_running() else 'normal'
        for button in self.device_buttons:button.configure(state=device_state)
        progress = optuna_progress(self.run.path, self.run.settings)
        self.resume_button.configure(state='normal' if progress['resumable'] and not self.busy else 'disabled')
        can_stop = progress['status'] == 'running' and progress['stop_supported'] and not progress['stop_requested']
        stop_text = 'Stop Optuna'
        if progress['stop_requested']:
            stop_text = 'Stopping...'
        elif progress['status'] == 'running' and not progress['stop_supported']:
            stop_text = 'Stop unavailable (older execution)'
        self.stop_button.configure(state='normal' if can_stop else 'disabled',
                                   text=stop_text)
        self.progress_updated = time.monotonic()
        self.progress_table.delete(*self.progress_table.get_children())
        for trial in progress['trials']:
            value = '-' if trial['validation_cross'] is None else f"{trial['validation_cross']:.7g}"
            label = f"{trial['number']} (B)" if trial['baseline'] else str(trial['number'])
            self.progress_table.insert('', 'end', iid=str(trial['number']), values=(
                label, trial['epoch'], value, trial['best_epoch'] or '-', trial['stop']))
        if not progress['trials']:
            self.progress_text.set(progress.get('message', 'No Optuna trials yet.'))
            self.early_stopping_text.set('')
            self.epoch_bar.configure(value=0)
            return
        trial = progress['trials'][-1]
        record = trial.get('last_record', {})
        def metric(key):
            value = record.get(key)
            return '-' if value is None else f'{value:.7g}'
        value = '-' if trial['validation_cross'] is None else f"{trial['validation_cross']:.8g}"
        best = '-' if trial['best_cross'] is None else f"{trial['best_cross']:.8g}"
        self.progress_text.set(
            f"Completed: {progress['completed']} / {progress['total']} | Study: {progress['status']}\n"
            f"Trial {trial['number']}{' (baseline)' if trial['baseline'] else ''} | "
            f"Epoch {trial['epoch']} / {trial['maximum']} | {trial['stop']}\n"
            f"Validation full cross: {value}\nBest: {best} at epoch {trial['best_epoch'] or '-'}"
            f"\nSubstage: {trial.get('frequency_substage') or '-'} | "
            f"Train active/full: {metric('cross')} / {metric('full_cross')}"
            f"\nVal. active: {metric('validation_active_cross')} | "
            f"N train: {record.get('observations','-')} / {record.get('full_observations','-')}"
            f"\nN validation active/full: {record.get('validation_observations','-')} / {record.get('validation_full_observations','-')}")
        self.epoch_bar.configure(maximum=trial['maximum'], value=trial['epoch'])
        stopped = [row for row in progress['trials'] if row['stop'].startswith('Early stopping')]
        patience = f"No improvement: {trial['waiting']} / {trial['patience']} epochs" if trial['patience'] else 'Early stopping disabled'
        if record.get('selection_eligible') is False:
            patience = 'Early stopping and best selection begin in substage 5.'
        if stopped:
            previous = stopped[-1]
            patience += f"\nLast early stopping: trial {previous['number']} at epoch {previous['epoch']}."
        self.early_stopping_text.set(patience)
        self.progress_table.see(str(trial['number']))

    def stop_optuna(self):
        if self.run is None: return
        try:
            request_stop(self.run.path)
        except (OSError, ValueError, KeyError) as exc:
            messagebox.showerror('Stop Optuna', str(exc), parent=self.root)
            return
        self.message.set('Stop requested. Finishing the current epoch and saving checkpoints. Keep this window open.')
        self.refresh_progress()

    def save_config(self):
        if self.busy or self.run is None: return
        try:
            self.run.save_configuration(self.editor.get('1.0','end'))
            self.refresh_status()
            self.load_strategy(self.run.settings)
            self.message.set('Saved. Results from a different configuration are marked stale.')
        except (ValueError, OSError, yaml.YAMLError) as exc:
            messagebox.showerror('Configuration', str(exc), parent=self.root)

    def set_busy(self, value):
        self.busy = value
        state = 'disabled' if value else 'normal'
        for widget in (self.base_button, self.refresh_button, self.open_button, self.create_button, self.delete_button, self.preprocess, self.training):
            widget.configure(state=state)
        for widget in (*self.strategy_buttons, *self.device_buttons, self.dispersion_checkbox, *self.strategy_widgets, self.apply_strategy_button, self.compare_button): widget.configure(state=state)
        self.editor.configure(state=state)
        self.save_button.configure(state=state)
        if not value:
            self.create_button.configure(state='normal' if getattr(self,'selected_preprocessing',None) else 'disabled')
            selected=self.training.curselection()
            self.delete_button.configure(state='normal' if selected else 'disabled')
            self.open_button.configure(state='normal' if selected else 'disabled')
        self.refresh_status()

    def execute(self, step, *, resume=False):
        if self.busy or self.run is None: return
        saved = read_settings(self.run.path)
        try: edited = yaml.safe_load(self.editor.get('1.0','end'))
        except (ValueError, yaml.YAMLError):
            messagebox.showerror('Configuration','Correct and save the configuration.',parent=self.root);return
        if edited != saved:
            messagebox.showerror('Configuration','Save your configuration changes first.',parent=self.root);return
        status = self.run.statuses()[step]
        if not status['runnable']: return
        rerun = not resume and status['status'] != 'pending'
        prompt = 'Resume Optuna from its saved checkpoint?' if resume else f'Start {LABELS[step]}?'
        if rerun: prompt += '\nPrevious results and dependent results will be archived and invalidated.'
        if not messagebox.askyesno('Execute step',prompt,parent=self.root):return
        if step=='pilot' and not self.run.path.name.startswith(run_prefix(saved)):
            try:
                destination=self.run.model_destination()
                self.run=TrainingRun(destination);self.run_text.set(str(destination))
                self.training_paths=training_runs(self.selected_preprocessing)
                self.training.delete(0,'end')
                for candidate in self.training_paths:self.training.insert('end',candidate.name)
                self.training.selection_set(self.training_paths.index(destination))
            except (OSError,ValueError) as exc:
                messagebox.showerror('Training Run',str(exc),parent=self.root);return
        selected_run = self.run
        self.set_busy(True); self.message.set(f'Running {LABELS[step]}. Progress is shown in Live execution.')
        self.tabs.select(self.live_tab)
        def worker():
            try:
                from .workflow import progress_sink
                with progress_sink(self.progress_events.put):
                    result = selected_run.execute(step, rerun=rerun, **({'resume': True} if resume else {}))
                text = 'Optuna stopped. Saved trials and checkpoints are preserved.' if result == 'stopped' else f'Completed: {LABELS[step]}'
                self.messages.put((True, text))
            except BaseException as exc:
                self.messages.put((False, str(exc)))
        threading.Thread(target=worker, daemon=False).start()

    def poll(self):
        lines = []
        for _ in range(200):
            try:
                record = self.progress_events.get_nowait()
            except queue.Empty:
                break
            try:
                lines.append(progress_line(record))
            except (KeyError, TypeError, ValueError) as exc:
                # A display-only event must not stop polling or strand the
                # completion message while the training worker keeps running.
                lines.append(f'Progress display error ({exc}): '+json.dumps(record,default=str))
        if lines:
            self.live_output.configure(state='normal')
            self.live_output.insert('end', '\n'.join(lines)+'\n')
            excess = int(self.live_output.index('end-1c').split('.')[0]) - 5000
            if excess > 0:
                self.live_output.delete('1.0', f'{excess+1}.0')
            self.live_output.see('end')
            self.live_output.configure(state='disabled')
        try:
            success, text = self.messages.get_nowait()
        except queue.Empty: pass
        else:
            self.set_busy(False); self.message.set(text)
            if not success:messagebox.showerror('Execution did not complete',text,parent=self.root)
        if self.run is not None and time.monotonic() - self.progress_updated >= 1.:
            self.refresh_progress()
        self.root.after(200,self.poll)

    def close(self):
        if self.busy:
            messagebox.showinfo('Active execution','Wait for the active step to finish before closing the window.',parent=self.root)
            return
        self.root.destroy()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base-dir',type=Path)
    parser.add_argument('--template',type=Path,default=Path(__file__).resolve().parents[1]/'configuration.yaml')
    args=parser.parse_args()
    base=args.base_dir
    if base is None:
        shared=Path(__file__).resolve().parents[1]/'phd_configuration/config.yaml'
        base=Path(yaml.safe_load(shared.read_text())['BASE_DIR'])
    root=tk.Tk()
    Application(root,base,args.template)
    root.mainloop()


if __name__=='__main__':main()
