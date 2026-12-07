"""Generate phase-level descriptive statistics from completed runs."""
from collections import defaultdict
import csv
from pathlib import Path
import h5py
import numpy as np
from .run import csv_rows


def grouped_csv(path, keys):
    groups=defaultdict(list)
    with path.open() as stream:
        for row in csv.DictReader(stream):
            groups[tuple(row[k] for k in keys)].append(row)
    return groups


def summarize(root):
    results=[]
    keys=('amplitude_percent','phase_deg','style','noise_sigma')
    with h5py.File(root/'d.h5') as archive:
        for labels, rows in grouped_csv(root/'d.csv',keys).items():
            values=[float(row['relative_l2_percent']) for row in rows]
            reference=float(rows[0]['reference_l2_percent'])
            times=[float(row['waveform_peak_rmse_ms']) for row in rows]
            a,b,style,noise=labels
            g=archive[f'single_runs/{style}_{a}_{b}_{float(noise):g}']
            voxel_std=g['model_std'][:]
            results.append(dict(zip(keys,labels))|dict(
                n=len(values),mean_l2_percent=np.mean(values),median_l2_percent=np.median(values),
                std_l2_percentage_points=np.std(values,ddof=1) if len(values)>1 else np.nan,
                p05_l2_percent=np.quantile(values,.05),p95_l2_percent=np.quantile(values,.95),
                fraction_beating_reference=np.mean(np.asarray(values)<reference),
                peak_rmse_mean_ms=np.mean(times),
                across_voxel_rms_of_mc_std_ms_per_km=1000*np.sqrt(np.mean(voxel_std**2))))
    csv_rows(root/'d_summary.csv',results)
    results=[]
    with h5py.File(root/'e.h5') as archive:
        for (events,),rows in grouped_csv(root/'e.csv',('events',)).items():
            values=np.array([float(row['relative_l2_percent']) for row in rows])
            reference=float(rows[0]['reference_l2_percent'])
            run=archive[f'single_runs/{events}']
            voxel_std=run['std'][:]
            active=np.any([run[f'{j}/active'][:] for j in range(len(rows))],axis=0)
            model=run['mean'][:]
            truth=archive['single'][:]
            results.append(dict(events=int(events),draws=len(values),mean_l2_percent=values.mean(),
                                min_l2_percent=values.min(),max_l2_percent=values.max(),
                                mean_model_l2_percent=100*np.linalg.norm(model-truth)/np.linalg.norm(truth),
                                fraction_beating_reference=np.mean(values<reference),
                                minimum_effective_rank=min(int(row['effective_rank']) for row in rows),
                                maximum_effective_rank=max(int(row['effective_rank']) for row in rows),
                                across_voxel_rms_of_mc_std_ms_per_km=1000*np.sqrt(np.mean(voxel_std**2)),
                                across_active_voxel_rms_of_mc_std_ms_per_km=1000*np.sqrt(np.mean(voxel_std[active]**2))))
    csv_rows(root/'e_summary.csv',results)


if __name__=='__main__':
    summarize(Path(__file__).parent/'results')
