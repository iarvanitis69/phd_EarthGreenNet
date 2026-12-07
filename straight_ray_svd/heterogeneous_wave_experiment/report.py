"""Export record-level diagnostics and matched comparisons from a completed run."""
import csv
import gzip

import h5py
import numpy as np


def read_rows(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def write_rows(path, rows):
    if rows:
        with path.open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def matched_comparisons(output):
    rows = read_rows(output/'sensitivity_by_seed.csv')
    keys = ('frequency_hz', 'displacement_m', 'timing', 'seed')
    lookup = {tuple(row[key] for key in keys): row for row in rows if row['percent']=='0'}
    groups = {}
    factors = ('percent', 'correlation_m', 'frequency_hz', 'displacement_m', 'timing')
    for row in rows:
        if row['percent']=='0':
            continue
        baseline = lookup.get(tuple(row[key] for key in keys))
        if baseline is not None:
            groups.setdefault(tuple(row[key] for key in factors), []).append((row, baseline))
    results = []
    for case, values in groups.items():
        for name in ('envelope_peak', 'energy_centroid'):
            metric = f'q_{name}'
            q = np.asarray([float(row[metric])-float(base[metric]) for row, base in values])
            q = q[np.isfinite(q)]
            if len(q):
                results.append(dict(zip(factors, case)) | dict(method=name, seeds=len(q),
                                    difference_q_seed_mean=q.mean(),
                                    difference_q_seed_std=q.std(ddof=1) if len(q)>1 else np.nan,
                                    seeds_lower_than_homogeneous=int((q<0).sum())))
    write_rows(output/'matched_homogeneous_comparison.csv', results)


def summarize_svd(output):
    path = output/'conditional_svd.csv'
    if not path.exists():
        return
    factors = ('percent', 'correlation_m', 'frequency_hz', 'displacement_m', 'method')
    metrics = ('model_rmse_s_per_km','active_rmse_s_per_km',
               'reference_rmse_s_per_km','active_reference_rmse_s_per_km')
    groups = {}
    for row in read_rows(path):
        groups.setdefault(tuple(row[key] for key in factors), []).append(row)
    result = []
    for key, rows in groups.items():
        means = {metric: np.mean([float(row[metric]) for row in rows]) for metric in metrics}
        beats_reference = sum(float(r['model_rmse_s_per_km']) < float(r['reference_rmse_s_per_km']) for r in rows)
        result.append(dict(zip(factors, key)) | dict(seeds=len(rows), beats_reference_count=beats_reference,
                                                    **means))
    write_rows(output/'conditional_svd_summary.csv', result)


def export_records(output):
    with h5py.File(output/'results.h5') as archive, gzip.open(output/'records.csv.gz', 'wt', newline='') as stream:
        writer = csv.writer(stream)
        radii = archive['displacements_m'][:]
        fields = ['percent','correlation_m','frequency_hz','seed','source_id','displacement_m','receiver_id',
                  'source_x_km','source_y_km','receiver_x_km','receiver_y_km',
                  *archive['diagnostic_names'].asstr()[:], 'energy_variance_s2']
        writer.writerow(fields)
        for config in archive.values():
            if not isinstance(config, h5py.Group):
                continue
            labels = [config.attrs[name] for name in ('percent','correlation_m','frequency_hz')]
            for seed_name, group in config.items():
                samples = group['diagnostics'][:]
                sources = group['source_km'][:]
                for i, j, k in np.ndindex(samples.shape[:3]):
                    writer.writerow([*labels, int(seed_name.split('_')[1]), i, radii[j], k,
                                     *sources[i,j], *archive['stations_km'][k],
                                     *samples[i,j,k], samples[i,j,k,4]**2])


def packet_summary(output):
    rows, fields = [], []
    with h5py.File(output/'results.h5') as archive:
        radii = archive['displacements_m'][:]
        for group in archive.values():
            if not isinstance(group, h5py.Group):
                continue
            labels = {key: group.attrs[key] for key in ('percent','correlation_m','frequency_hz')}
            diagnostics = []
            for name, realized in group.items():
                samples = realized['diagnostics'][:]
                diagnostics.append(samples)
                fields.append(labels | dict(seed=int(name.split('_')[1]),
                                             rms_slowness_perturbation_percent=realized.attrs['realized_std_percent'],
                                             cfl=realized.attrs['cfl'],
                                             points_per_wavelength_at_twice_f0=realized.attrs['points_per_wavelength_at_twice_f0'],
                                             padding_km=realized.attrs.get('padding_km', 0)))
            diagnostics = np.stack(diagnostics)
            for i, radius in enumerate(radii):
                data = diagnostics[:, :, i]
                count = data[..., 5]
                rows.append(labels | dict(displacement_m=radius, records=count.size,
                                          records_with_multiple_peaks=int((count>=2).sum()),
                                          mean_peak_count=count.mean(),
                                          median_energy_duration_90_s=np.median(data[..., 6]),
                                          median_energy_std_s=np.median(data[..., 4])))
    write_rows(output/'packet_diagnostics_summary.csv', rows)
    write_rows(output/'field_realization_stats.csv', fields)


def export_outputs(output):
    matched_comparisons(output)
    summarize_svd(output)
    export_records(output)
    packet_summary(output)
