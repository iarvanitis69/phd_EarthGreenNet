"""Validate preprocessing inputs before writing outputs and select child runs."""
from __future__ import annotations

from pathlib import Path
import h5py
import yaml

REQUIRED = ('config.yaml', 'boundaries.hd5', 'voxel_info.hd5')


def input_problems(folder: Path) -> list[str]:
    """Check actual required archives, without reading every event or spectrum."""
    folder = Path(folder)
    missing = [name for name in REQUIRED if not (folder/name).is_file()]
    if missing:
        return ['Missing: '+', '.join(missing)]
    problems = []
    try:
        config = yaml.safe_load((folder/'config.yaml').read_text(encoding='utf-8'))
        if not isinstance(config, dict) or 'STUDY_AREA' not in config:
            problems.append('config.yaml has no STUDY_AREA geometry.')
    except (OSError, ValueError, yaml.YAMLError) as error:
        problems.append(f'Cannot read config.yaml: {error}')
    for name, group in [('boundaries.hd5', 'collections/boundaries/events'),
                        ('voxel_info.hd5', 'collections/voxel_info/records')]:
        try:
            with h5py.File(folder/name, 'r') as handle:
                if group not in handle:
                    problems.append(f'{name} has no {group} group.')
        except (OSError, ValueError) as error:
            problems.append(f'Cannot read {name}: {error}')
    return problems


def validate_preprocessing(folder: Path) -> Path:
    """A run directory is required; the parent Events directory is insufficient."""
    folder = Path(folder).expanduser().resolve()
    problems = input_problems(folder)
    if problems:
        raise ValueError(f'Invalid preprocessing run: {folder}\n'+ '\n'.join(problems)
                         +'\nSelect a dated preprocessing run containing config.yaml, boundaries.hd5 and voxel_info.hd5, not the parent Events folder.')
    return folder


def discover_preprocessing_runs(parent: Path) -> list[Path]:
    """Find valid direct children; never traverse waveform/event trees recursively."""
    parent = Path(parent).expanduser().resolve()
    if not parent.is_dir(): return []
    return [child for child in sorted(parent.iterdir(), reverse=True)
            if child.is_dir() and not input_problems(child)]


def _choose_run(root, parent: Path, runs: list[Path]) -> Path | None:
    import tkinter as tk
    from tkinter import messagebox, ttk
    selected = None
    window = tk.Toplevel(root)
    window.title('Select preprocessing run')
    window.geometry('760x420')
    ttk.Label(window, text='Select the preprocessing run to use:').pack(anchor='w', padx=12, pady=(12, 4))
    ttk.Label(window, text=str(parent)).pack(anchor='w', padx=12, pady=(0, 10))
    box = tk.Listbox(window, exportselection=False)
    box.pack(fill='both', expand=True, padx=12)
    for path in runs: box.insert('end', path.name)
    box.selection_set(0); box.activate(0)
    def accept(event=None):
        nonlocal selected
        indices = box.curselection()
        if not indices: return
        try: selected = validate_preprocessing(runs[indices[0]])
        except ValueError as error:
            messagebox.showerror('Invalid preprocessing run', str(error), parent=window); return
        window.destroy()
    buttons = ttk.Frame(window); buttons.pack(fill='x', padx=12, pady=12)
    ttk.Button(buttons, text='Cancel', command=window.destroy).pack(side='right')
    ttk.Button(buttons, text='Open selected run', command=accept).pack(side='right', padx=8)
    box.bind('<Double-Button-1>', accept)
    window.bind('<Return>', accept)
    window.protocol('WM_DELETE_WINDOW', window.destroy)
    window.grab_set(); box.focus_set(); root.wait_window(window)
    return selected


def select_preprocessing(folder: Path | None = None) -> Path | None:
    """Return a valid explicit run or open a GUI to choose a run inside Events."""
    if folder is not None and not input_problems(folder):
        return validate_preprocessing(folder)
    import tkinter as tk
    from tkinter import filedialog, messagebox
    try:
        root = tk.Tk(); root.withdraw()
    except tk.TclError as error:
        raise RuntimeError('No display is available. Pass --preprocessing with a specific dated run containing config.yaml, boundaries.hd5 and voxel_info.hd5.') from error
    try:
        pending = folder
        initial = str(Path(folder).expanduser()) if folder else str(Path.home())
        while True:
            if pending is None:
                value = filedialog.askdirectory(parent=root, title='Select preprocessing run or its parent Events folder', initialdir=initial, mustexist=True)
                if not value: return None
                pending = Path(value)
            if not input_problems(pending): return validate_preprocessing(pending)
            runs = discover_preprocessing_runs(pending)
            if runs: return _choose_run(root, pending, runs)
            messagebox.showerror('No preprocessing runs found', str(pending)+'\n'+'\n'.join(input_problems(pending))
                                 +'\nChoose a dated preprocessing folder with all three required files.', parent=root)
            initial = str(pending); pending = None
    finally: root.destroy()
