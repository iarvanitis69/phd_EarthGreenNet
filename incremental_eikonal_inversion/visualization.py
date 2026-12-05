"""Standalone scientific figures; no interactive dependencies or GUI required."""
from __future__ import annotations

import os
from pathlib import Path
import numpy as np


def plots(state, folder: Path, *, initial=None, history=(), ray_changes=None, field=None) -> None:
    """Model slices, loss/recovery history, ray set differences and repaired nodes."""
    os.environ.setdefault('MPLCONFIGDIR', '/tmp/incremental-eikonal-matplotlib')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    folder.mkdir(parents=True, exist_ok=True)
    g = state.grid; slow = state.slowness
    arrays = dict(a=state.a, slowness_s_per_km=slow, velocity_km_per_s=1/slow, active_rays=state.N,
                  slowness_change_percent=100*(slow/g.reference-1),
                  velocity_change_percent=100*(g.reference/slow-1))
    for name, array in arrays.items():
        fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
        for axis, ax in enumerate(axes):
            mid = g.shape[axis]//2
            image = np.take(array, mid, axis=axis).T
            remaining = [d for d in range(3) if d != axis]
            extent = [g.origin[remaining[0]], g.origin[remaining[0]]+g.spacing[remaining[0]]*g.shape[remaining[0]],
                      g.origin[remaining[1]], g.origin[remaining[1]]+g.spacing[remaining[1]]*g.shape[remaining[1]]]
            im = ax.imshow(image, origin='lower', extent=extent, aspect='auto')
            ax.set_xlabel('XYZ'[remaining[0]]+' (km)'); ax.set_ylabel('XYZ'[remaining[1]]+' (km)')
            ax.set_title(f'{"XYZ"[axis]} mid-slice'); fig.colorbar(im, ax=ax, shrink=.8)
        fig.suptitle(name); fig.tight_layout(); fig.savefig(folder/f'{name}.png', dpi=140); plt.close(fig)
    if initial is not None:
        fig, axes = plt.subplots(1, 2, figsize=(8, 3.5))
        for ax, a, title in zip(axes, (initial, state.a), ('initial a', 'final a')):
            ax.hist(a.ravel(), bins=30); ax.set_title(title)
        fig.tight_layout(); fig.savefig(folder/'initial_final_a.png', dpi=140); plt.close(fig)
    if history:
        fig, axes = plt.subplots(1, 2, figsize=(9, 3.5))
        axes[0].plot([r.get('training_mse', np.nan) for r in history], label='training MSE')
        axes[0].plot([r.get('validation_mse', np.nan) for r in history], label='validation MSE')
        axes[0].set_ylabel('s²'); axes[0].legend(); axes[0].set_xlabel('accepted update')
        for key in ('a_relative_error', 'slowness_relative_error', 'velocity_relative_error'):
            if any(key in r for r in history):
                axes[1].plot([r.get(key, np.nan) for r in history], label=key)
        axes[1].set_xlabel('accepted update'); axes[1].set_ylabel('relative recovery error')
        if axes[1].lines:
            axes[1].legend(fontsize=7)
        fig.tight_layout(); fig.savefig(folder/'loss_and_recovery.png', dpi=140); plt.close(fig)
    if ray_changes:
        fig = plt.figure(figsize=(9, 7)); ax = fig.add_subplot(111, projection='3d')
        old, new, delta = ray_changes
        if old is not None:
            ax.plot(*old.path.T, label='old curved ray')
        ax.plot(*new.path.T, label='new curved ray')
        for name, color in (('added', 'green'), ('removed', 'red'), ('common', 'gray')):
            ids = np.asarray(list(delta[name]), dtype=int)
            if len(ids):
                xyz = g.centers.reshape(-1, 3)[ids]
                ax.scatter(*xyz.T, s=22, alpha=.5, color=color, label=name)
        ax.set(xlabel='X (km)', ylabel='Y (km)', zlabel='Z (km)'); ax.legend()
        fig.tight_layout(); fig.savefig(folder/'ray_added_removed_common.png', dpi=140); plt.close(fig)
    if field is not None:
        fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
        k = field.times.shape[2]//2
        axes[0].imshow(field.times[:, :, k].T, origin='lower'); axes[0].set_title('travel time (s), node slice')
        axes[1].imshow(field.recomputed[:, :, k].T, origin='lower', vmin=0, vmax=1)
        axes[1].set_title('recomputed nodes (1) / reused (0)')
        fig.tight_layout(); fig.savefig(folder/'time_field_recomputed_nodes.png', dpi=140); plt.close(fig)
