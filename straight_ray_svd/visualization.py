"""Save static experiment figures."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def singular_values(values, path):
    fig, axis = plt.subplots()
    positive = values > 0
    axis.semilogy(np.arange(1, len(values)+1)[positive], values[positive], '.-')
    axis.set(xlabel='Singular value index', ylabel='Singular value (km)')
    fig.savefig(path, dpi=140, bbox_inches='tight')
    plt.close(fig)


def slices(panels, grid, path):
    fig, axes = plt.subplots(1, len(panels), figsize=(3.5*len(panels), 3.5), squeeze=False)
    depth = grid.shape[2]//2
    for axis, (label, values) in zip(axes[0], panels.items()):
        plane = np.asarray(values).reshape(grid.shape)[:, :, depth]
        image = axis.imshow(plane.T, origin='lower')
        axis.set(title=label, xlabel='Voxel x', ylabel='Voxel y')
        fig.colorbar(image, ax=axis, shrink=.72)
    fig.suptitle(f'Voxel layer z = {depth}')
    fig.tight_layout()
    fig.savefig(path, dpi=140, bbox_inches='tight')
    plt.close(fig)


def validation_errors(rows, path):
    fig, axis = plt.subplots()
    for name in dict.fromkeys(row['observation'] for row in rows):
        scores = [row['rmse_s'] for row in rows if row['observation'] == name]
        axis.plot(np.arange(1, len(scores)+1), scores, 'o-', label=name)
    axis.set(xlabel='Regularization candidate (CSV order within each observable)', ylabel='Validation RMSE (s)')
    axis.legend()
    fig.savefig(path, dpi=140, bbox_inches='tight')
    plt.close(fig)


def nez_sensitivity_plots(output, model_rows, synthetic_rows):
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharex=True, sharey=True)
    for axis, radius in zip(axes.flat, (50, 100, 200, 500)):
        subset = [row for row in model_rows if row['radius_m'] == radius]
        for method in dict.fromkeys(row['method'] for row in subset):
            rows = [row for row in subset if row['method'] == method]
            axis.plot([row['lambda_km'] for row in rows], [1000*row['rms_std_s_per_km'] for row in rows],
                      'o-', label=method)
        axis.set_xscale('symlog', linthresh=.1)
        axis.set_title(f'{radius} m')
    axes[0, 0].legend()
    fig.supxlabel('Tikhonov damping λ (km)')
    fig.supylabel('RMS of voxel Monte Carlo std (ms/km)')
    fig.tight_layout()
    fig.savefig(output/'model_stability.png', dpi=140, bbox_inches='tight')
    plt.close(fig)

    media = tuple(dict.fromkeys(row['medium'] for row in synthetic_rows))
    fig, axes = plt.subplots(len(media), 2, figsize=(10, 8), sharex=True, sharey=True)
    for row_index, medium in enumerate(media):
        for column, timing in enumerate(('absolute', 'station_pair')):
            axis = axes[row_index, column]
            for method in ('P', 'peak_envelope'):
                rows = [row for row in synthetic_rows if (row['medium'], row['timing'], row['method'])
                        == (medium, timing, method)]
                axis.plot([int(row['radius_m']) for row in rows],
                          [1000*float(row['rms_s']) for row in rows], 'o-', label=method)
            axis.set_title(f"{medium} · {timing.replace('_', ' ')}")
    axes[0, 0].legend()
    fig.supxlabel('Source displacement (m)')
    fig.supylabel('RMS time change (ms)')
    fig.tight_layout()
    fig.savefig(output/'synthetic_source_sensitivity.png', dpi=140, bbox_inches='tight')
    plt.close(fig)
