"""Small known-geometry pilot followed by exact cached candidate kernels."""
import argparse
import csv
from pathlib import Path
import resource
import tempfile
import time

import h5py
import numpy as np
import yaml

from ..heterogeneous_wave_experiment.wave import compile_solver
from .forward_models import ForwardModels
from .iterative_inversion import METHODS, Jacobians, invert, model_scopes, scan
from .jacobian_wave import WaveJacobians
from .svd_solver import contrasts
from .uncertainty_analysis import monte_carlo
from .validation import holdout, multi_voxel_checks, spot_checks


def write_csv(path, rows):
    if rows:
        with path.open('w',newline='') as stream:
            writer = csv.DictWriter(stream,fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def positions(config):
    fixed = np.asarray(config['training_seed_positions_km'])
    rng = np.random.default_rng(config['seed'])
    later = rng.uniform(1,3.8,(max(config['event_counts'])-len(fixed),2))
    return dict(training=np.concatenate((fixed,later)),validation=np.asarray(config['validation_sources_km']),
                test=np.asarray(config['test_sources_km']))


def record_runtime(models,wave,path,started):
    stats = dict(elapsed_s=time.perf_counter()-started,wave_solves=models.wave_count,
                 mean_wave_s=models.wave_seconds/max(1,models.wave_count),wave_seconds=models.wave_seconds,
                 peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
                 jacobian_builds=len(wave.profiles),hardware='CPU C++ acoustic, NumPy/SciPy SVD and scikit-fmm')
    write_csv(path/'runtime.csv',[stats])
    write_csv(path/'jacobian_benchmarks.csv',wave.profiles)
    print(stats,flush=True)
    return stats


def compare_case(models,jacobians,archive,truth,events,observations,n,case,variants):
    subset = events['training'][:n]
    b = contrasts(observations['training'][:n])
    group = archive.create_group(case)
    common = np.any(np.asarray([models.straight(source)>0 for source in events['training'][:5]]),axis=(0,1))
    group['sources_km'] = subset
    group['observed_p_s'] = observations['training'][:n]
    group['common_mask'] = common
    metrics, history, attempts, scores = [], [], [], []
    for label,method,forward,iterations,bounded in variants:
        tags = dict(case=case,events=n,variant=label,method=method,forward_model=forward)
        fit = group.create_group(label)
        model, steps, trials, diagonal, stop = invert(
            models,jacobians,method,forward,subset,b,fit,iterations=iterations,bounded=bounded)
        metrics.extend(tags | row for row in model_scopes(model,truth,diagonal,common))
        metrics.extend(tags | dict(variant=f'{label}_reference') | row
                       for row in model_scopes(models.reference,truth,diagonal,common))
        for row in steps:
            iteration = fit[f"iteration_{row['iteration']}"]
            history.append(tags | row | dict(termination=stop if row is steps[-1] else '',
                            before_error_percent=100*np.linalg.norm(iteration['input_model'][:]-truth)/np.linalg.norm(truth),
                            after_error_percent=100*np.linalg.norm(iteration['output_model'][:]-truth)/np.linalg.norm(truth)))
        attempts.extend(tags | row for row in trials)
        for split in ('validation','test'):
            scores.extend(tags | row for row in holdout(models,model,split,events[split],observations[split]))
            scores.extend(tags | dict(variant=f'{label}_reference') | row
                          for row in holdout(models,models.reference,split,events[split],observations[split]))
    print(f'{case}: completed {len(variants)} inversions',flush=True)
    return metrics, history, attempts, scores


def known(config, models, wave, output):
    started = time.perf_counter()
    events = positions(config)
    models.calibrate(events['training'][:2])
    jacobians = Jacobians(models,wave)
    output.mkdir(parents=True,exist_ok=True)
    archive_path = output/'results.h5'
    if archive_path.exists():
        raise FileExistsError(archive_path)
    metrics, history, attempts, scores = [], [], [], []
    with h5py.File(output/'results.incomplete.h5','w') as archive:
        archive.attrs['config_yaml'] = yaml.safe_dump(config)
        archive['station_km'] = models.stations
        archive['fixed_p_threshold'] = models.threshold
        archive['S_ref_s_per_km'] = models.reference
        archive['planned_event_counts'] = config['event_counts']
        for name,value in events.items():
            archive[f'sources/{name}'] = value
        for model in ('homogeneous','gaussian','layered','random'):
            truth = models.truth(model)
            archive[f'truth/{model}/acoustic_grid_s_per_km'] = truth
            archive[f'truth/{model}/voxels_s_per_km'] = models.voxel_means(truth)
        def run(truth_name,n,label,variants):
            truth = archive[f'truth/{truth_name}/voxels_s_per_km'][:]
            for table,rows in zip((metrics,history,attempts,scores),
                                  compare_case(models,jacobians,archive,truth,events,observations,n,label,variants)):
                table.extend(rows)
            archive.flush()
            for filename, rows in [('slowness_errors.csv',metrics),('convergence.csv',history),
                                   ('line_search.csv',attempts),('holdout.csv',scores)]:
                write_csv(output/filename,rows)
        for truth_name in ('homogeneous','gaussian'):
            medium = archive[f'truth/{truth_name}/acoustic_grid_s_per_km'][:]
            observations = {split: models.predict('wave',medium,sources[:5] if split=='training' else sources)
                            for split,sources in events.items()}
            for split,values in observations.items():
                archive[f'observations/{truth_name}/{split}_P_s'] = values
            if truth_name=='homogeneous':
                run(truth_name,2,'homogeneous_2',[(method,method,method,2,False) for method in METHODS])
                initial = wave.get(models.reference,events['training'][0])[1]
                write_csv(output/'numerical_checks.csv',spot_checks(models,wave,events['training'][0],initial))
            else:
                run(truth_name,5,'gaussian_5',[(method,method,method,2,False) for method in METHODS]
                    +[(f'{m}_bounded',m,m,1,True) for m in METHODS])
                run(truth_name,2,'gaussian_2',[(method,method,method,1,False) for method in METHODS])
                run(truth_name,5,'gaussian_controlled',[(m,m,'wave',1,False) for m in METHODS])
                write_csv(output/'regularization_scan.csv',scan(
                    models,jacobians,events['training'][:5],contrasts(observations['training']),
                    events['validation'],contrasts(observations['validation'])))
        archive.attrs.update(record_runtime(models,wave,output,started))
    (output/'results.incomplete.h5').replace(archive_path)


def radius_case(config, models, wave, output, radius):
    started = time.perf_counter()
    root = output/f'mc_{radius}_m'
    root.mkdir(parents=True,exist_ok=True)
    if (root/'results.h5').exists():
        raise FileExistsError(root/'results.h5')
    with h5py.File(output/'results.h5') as known_archive:
        models.threshold = known_archive['fixed_p_threshold'][:]
        nominal = known_archive['sources/training'][:2]
        observations = known_archive['observations/gaussian/training_P_s'][:2]
        truth = known_archive['truth/gaussian/voxels_s_per_km'][:]
        # Load the exact nominal kernels of the original reference state.
        # This is byte-identical reuse, not reuse at a shifted source.
        nominal_J = known_archive['gaussian_2/wave/iteration_0/raw_J'][:]
    jacobians = Jacobians(models,wave)
    for i,source in enumerate(nominal):
        jacobians.cache[('wave',models.reference.tobytes(),tuple(source))] = nominal_J[i]
    with h5py.File(root/'results.incomplete.h5','w') as archive:
        archive['S_true'] = truth
        archive['S_ref'] = models.reference
        archive['nominal_sources_km'] = nominal
        archive.attrs['radius_m'] = radius
        rows,reuse,summary = monte_carlo(models,jacobians,nominal,observations,truth,radius,archive)
        write_csv(root/'draw_errors.csv',rows)
        write_csv(root/'reuse_check.csv',reuse)
        write_csv(root/'uncertainty_summary.csv',summary)
        archive.attrs.update(record_runtime(models,wave,root,started))
    (root/'results.incomplete.h5').replace(root/'results.h5')


def main():
    directory = Path(__file__).parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['known','mc','plots','audit'])
    parser.add_argument('--radius',type=int)
    parser.add_argument('--config',type=Path,default=directory/'config.yaml')
    parser.add_argument('--output',type=Path,default=directory/'results')
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())
    if args.stage=='plots':
        from .visualization import plot_results
        plot_results(args.output,config)
        return
    with tempfile.TemporaryDirectory() as binary:
        models = ForwardModels(compile_solver(binary),config)
        wave = WaveJacobians(models)
        if args.stage=='known':
            known(config,models,wave,args.output)
        elif args.stage=='audit':
            with h5py.File(args.output/'results.h5') as archive:
                models.threshold = archive['fixed_p_threshold'][:]
                groups = ('homogeneous_2','gaussian_5')
                rows = []
                for key in groups:
                    group = archive[f'{key}/wave']
                    for name in sorted(group):
                        if not name.startswith('iteration_'):
                            continue
                        iteration = group[name]
                        source = archive[f'{key}/sources_km'][0]
                        rows.extend(dict(case=key,iteration=name,**row) for row in multi_voxel_checks(
                            models,source,iteration['input_model'][:],iteration['raw_J'][0]))
            write_csv(args.output/'multi_voxel_checks.csv',rows)
        else:
            if args.radius not in config['radii_m']:
                parser.error('specify --radius from the configured radii')
            radius_case(config,models,wave,args.output,args.radius)


if __name__=='__main__':
    main()
