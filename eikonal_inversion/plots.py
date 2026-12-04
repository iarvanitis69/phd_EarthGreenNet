"""Standalone diagnostic figures; all plotting uses a headless backend."""
from __future__ import annotations

from pathlib import Path
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import h5py
import numpy as np


def history_plots(folder: Path) -> None:
    path = folder/'history.jsonl'
    if not path.exists(): return
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if not rows: return
    fields = ['arrival', 'spatial', 'prior', 'total', 'rmse_ms', 'gradient_norm',
              'validation_arrival', 'weighted_spatial', 'weighted_prior']
    figure, axes = plt.subplots(3, 3, figsize=(13, 10))
    for axis, key in zip(axes.ravel(), fields):
        selected = [r for r in rows if r.get(key) is not None]
        axis.plot([r['iteration'] for r in selected], [r[key] for r in selected])
        axis.set(xlabel='Accepted L-BFGS iteration', ylabel=key)
        axis.grid(alpha=.2)
    figure.tight_layout(); figure.savefig(folder/'iteration_diagnostics.png', dpi=140); plt.close(figure)


def result_plots(folder: Path, path: Path) -> None:
    with h5py.File(path, 'r') as handle:
        model = {k: v[()] for k, v in handle['model'].items()}
        before = np.concatenate([g['initial_residual_s'][()] for g in handle['events'].values()])
        after = np.concatenate([g['final_residual_s'][()] for g in handle['events'].values()])
        sensitivity = handle['diagnostics/data_sensitivity_diag_JtWJ'][()] if 'diagnostics/data_sensitivity_diag_JtWJ' in handle else None
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    bins = np.histogram_bin_edges(np.r_[before, after], bins=45)
    axes[0].hist(before*1000, bins=bins*1000, alpha=.5, label='initial')
    axes[0].hist(after*1000, bins=bins*1000, alpha=.5, label='final')
    axes[0].set_xlabel('Pair residual (ms)'); axes[0].legend()
    axes[1].hist(model['initial_a'].ravel(), bins=30, alpha=.5, label='initial')
    axes[1].hist(model['final_a'].ravel(), bins=30, alpha=.5, label='final')
    axes[1].set_xlabel('a (dimensionless)'); axes[1].legend()
    axes[2].hist(model['sigmoid'].ravel(), bins=np.linspace(0, 1, 41))
    axes[2].set_xlabel('sigmoid(a)')
    fig.tight_layout(); fig.savefig(folder/'distributions.png', dpi=140); plt.close(fig)
    fields = ['initial_velocity', 'final_velocity', 'slowness_change_percent', 'velocity_change_percent']
    if sensitivity is not None:
        model['data_sensitivity'] = sensitivity
        fields.append('data_sensitivity')
    # Coordinates on imshow are the saved physical study-area axes, not array indices.
    origin, spacing = model['origin_km'], model['spacing_km']
    shape = model['final_a'].shape
    for normal, label in enumerate(('YZ', 'XZ', 'XY')):
        plane_axes = [d for d in range(3) if d != normal]
        fig, axes = plt.subplots(1, len(fields), figsize=(4*len(fields), 4))
        for axis, key in zip(axes, fields):
            plane = np.take(model[key], shape[normal]//2, axis=normal)
            x, y = plane_axes
            extent = [origin[x], origin[x]+shape[x]*spacing[x], origin[y], origin[y]+shape[y]*spacing[y]]
            image = axis.imshow(plane.T, origin='lower', extent=extent, aspect='auto', cmap='viridis')
            axis.set(title=key, xlabel=f'{"XYZ"[x]} (km)', ylabel=f'{"XYZ"[y]} (km)')
            fig.colorbar(image, ax=axis, shrink=.7)
        fig.suptitle(f'{label} section; {"XYZ"[normal]}={origin[normal]+(shape[normal]//2+.5)*spacing[normal]:.3g} km')
        fig.tight_layout(); fig.savefig(folder/f'model_{label}.png', dpi=140); plt.close(fig)


def optuna_plots(folder: Path, rows: list[dict]) -> None:
    complete = [r for r in rows if r.get('validation_arrival') is not None]
    if not complete: return
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    axes[0].plot([r['trial'] for r in complete], [r['validation_arrival'] for r in complete], 'o-')
    axes[0].set(xlabel='Trial', ylabel='Validation arrival loss (s²)')
    for axis, name in zip(axes[1:], ('lambda1', 'lambda2')):
        values = [r[name] for r in complete]
        axis.scatter(values, [r['validation_arrival'] for r in complete])
        axis.set_xscale('symlog', linthresh=1e-9)
        axis.set(xlabel=name+' (zero includes baseline)', ylabel='Validation arrival loss (s²)')
    fig.tight_layout(); fig.savefig(folder/'trials.png', dpi=140); plt.close(fig)
