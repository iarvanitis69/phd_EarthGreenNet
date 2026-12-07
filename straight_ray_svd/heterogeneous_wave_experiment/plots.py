"""Sensitivity summaries and wavefield snapshots on a shared pressure scale."""
import h5py
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def plot_results(output, rows):
    pairs = [row for row in rows if row['timing']=='station_pair']
    selected = list(dict.fromkeys((r['percent'], r['correlation_m'], r['frequency_hz']) for r in pairs))
    radii = sorted({r['displacement_m'] for r in pairs})
    fig, axes = plt.subplots(1, 2, figsize=(11, .38*len(selected)+2), sharey=True)
    for axis, observable, title in zip(axes, ('envelope_peak', 'energy_centroid'),
                                      ('Envelope peak / P', 'Energy centroid / P')):
        for index, config in enumerate(selected):
            for j, r in enumerate(radii):
                row = next(item for item in pairs if (item['percent'], item['correlation_m'],
                                                       item['frequency_hz'], item['displacement_m']) == (*config, r))
                mean, std = row[f'q_{observable}_pooled'], row[f'q_{observable}_seed_std']
                axis.scatter(mean, index + (j-1.5)*.15, color=f'C{j}', s=11,
                             label=f'{r} m' if index==0 else None)
                seed_mean = row[f'q_{observable}_seed_mean']
                if np.isfinite(std):
                    axis.hlines(index + (j-1.5)*.15, seed_mean-std, seed_mean+std, color=f'C{j}', alpha=.35)
        axis.axvline(1, color='.25', linewidth=.8)
        axis.set(xlabel='RMS ratio', title=title)
        axis.grid(axis='y', alpha=.2)
    axes[0].set_yticks(range(len(selected)), [f'{p}% / {ell or "—"} m / {f} Hz' for p,ell,f in selected])
    axes[1].legend(ncol=2, loc='best', fontsize=8)
    axes[0].invert_yaxis()
    fig.tight_layout()
    fig.savefig(output/'timing_ratios.png', dpi=150)
    plt.close(fig)
    snapshot_plot(output)
    waveform_example(output)
    from .report import export_outputs
    export_outputs(output)


def snapshot_plot(output):
    with h5py.File(output/'results.h5') as archive:
        cases = ('p0_l0_f5', 'p20_l100_f5', 'p20_l500_f5')
        if any(case not in archive for case in cases):
            return
        values = []
        seed = next(iter(archive[cases[0]]))
        stations = archive['stations_km'][:]
        width = None
        for case in cases:
            group = archive[case][seed]['snapshots_0m']
            values.append(group['pressure'][:])
            times = group['time_s'][:]
            source = group['source_km'][:]
            width = (values[-1].shape[-1]-1)*archive.attrs['dx_km']
        indices = [1,2,3,4]
        residuals = [values[1]-values[0], values[2]-values[0]]
        shown = values + residuals
        scale = np.percentile(abs(np.stack(values)[:,indices]), 99.5)
        fig, axes = plt.subplots(len(shown), len(indices), figsize=(11, 12), layout='constrained')
        for idx, (name, field) in enumerate(zip(
                ('Homogeneous', '±20%, L=100 m', '±20%, L=500 m', '100 m residual', '500 m residual'), shown)):
            for column, sample in enumerate(indices):
                axis = axes[idx,column]
                image = axis.imshow(field[sample].T, origin='lower', extent=(0,width,0,width),
                                    cmap='seismic', vmin=-scale, vmax=scale)
                axis.scatter(*stations.T, marker='v', s=8, c='black')
                axis.scatter(*source, marker='*', s=19, c='gold', edgecolor='black', linewidth=.25)
                if idx==0:
                    axis.set_title(f'{times[sample]:.2f} s')
                if column==0:
                    axis.set_ylabel(name)
                axis.set_xticks([])
                axis.set_yticks([])
        fig.colorbar(image, ax=axes, shrink=.55, label='Pressure, common scale')
        fig.savefig(output/'wavefield_snapshots.png', dpi=140)
        plt.close(fig)


def waveform_example(output):
    from scipy.signal import hilbert

    cases = ('p0_l0_f5', 'p20_l100_f5', 'p20_l500_f5')
    with h5py.File(output/'results.h5') as archive:
        if any(case not in archive for case in cases):
            return
        seed = next(iter(archive[cases[0]]))
        groups = [archive[case][seed] for case in cases]
        # Use the source and displacements available in the snapshot figure.
        baseline_peaks = groups[0]['diagnostics'][0, 0, :, 5]
        contrast = np.maximum(*[group['diagnostics'][0, 0, :, 5] for group in groups[1:]])-baseline_peaks
        receiver = int(np.argmax(contrast))
        scale = groups[0].attrs['normalization']
        series = [(g['time_s'][:], g['seismograms_pressure'][0, :, :, receiver]/scale,
                   g['diagnostics'][0, :, receiver]) for g in groups]
        receiver_xyz = archive['stations_km'][receiver]
    fig, axes = plt.subplots(3, 2, sharex=True, sharey=True, figsize=(10, 7), layout='constrained')
    names = ('Homogeneous', '±20%, L=100 m', '±20%, L=500 m')
    for i, (time, traces, diag) in enumerate(series):
        for j, index in enumerate((0, -1)):
            axis = axes[i,j]
            trace = traces[index]
            pad = round(1/(time[1]-time[0]))
            env = abs(hilbert(np.pad(trace, (pad,pad))))[pad:-pad]
            axis.plot(time,trace,linewidth=.8,label='Pressure')
            axis.plot(time,env,linewidth=.9,label='Envelope')
            axis.axvline(diag[index,0],color='tab:green',linestyle='--',linewidth=.8,label='First P')
            axis.axvline(diag[index,2],color='tab:red',linestyle=':',linewidth=.9,label='Envelope peak')
            if not j:
                axis.set_ylabel(names[i])
            if not i:
                axis.set_title(('Baseline source','Source displaced 500 m')[j])
    axes[0,1].legend(fontsize=8, loc='upper right')
    fig.supxlabel('Time (s)')
    fig.suptitle(f'Receiver {receiver} at ({receiver_xyz[0]:.1f}, {receiver_xyz[1]:.1f}) km, {seed}')
    fig.savefig(output/'example_seismograms.png', dpi=140)
    plt.close(fig)
