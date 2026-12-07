"""Reproduce the previous geometry and run the bounded six-variant pilot."""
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
from ..wave_kernel_inversion.iterative_inversion import rms
from ..wave_kernel_inversion.resolution_analysis import errors
from ..wave_kernel_inversion.svd_solver import contrasts
from .inversion import invert, score_model
from .monte_carlo import paired_locations, summarize
from .observations import OBS, compare_oracle, event_diagnostics, pick
from .ray_models import RayModels

MODELS = ('homogeneous','layered','gaussian','random')
METHODS = ('straight','eikonal')


def write_csv(path,rows):
    if rows:
        with path.open('w',newline='') as stream:
            writer = csv.DictWriter(stream,fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def waveform_data(models,sources,truth,config,out):
    traces = np.asarray([models.wave(truth,source) for source in sources])
    out.create_dataset('seismograms_pressure',data=traces,compression='gzip',shuffle=True)
    picks = np.asarray([pick(trace,models.dt,models.threshold,config['frequency_hz'],config)
                        for trace in traces])
    out['picks_s'] = picks
    out['delay_envelope_s'] = picks[...,1]-picks[...,0]
    out['delay_centroid_s'] = picks[...,2]-picks[...,0]
    return picks


def oracle_check(models,sources,truth,picks,out):
    predicted = models.predict('eikonal',truth,sources)
    rows,pairs,time_diffs,pick_diffs = compare_oracle(predicted,picks)
    out['oracle_eikonal_s'] = predicted
    out['station_pairs'] = pairs
    out['oracle_eikonal_pair_differences_s'] = time_diffs
    out['observed_pair_differences_s'] = pick_diffs
    return rows


def boundary_check(models,configs,truth,source,nominal,model_name):
    alternate = RayModels(models.propagate,configs | {'padding_km':configs['boundary_check_padding_km']})
    alternate.threshold = models.threshold
    trace = alternate.wave(truth,source)
    picked = pick(trace,models.dt,models.threshold,configs['frequency_hz'],configs)
    models.wave_count += alternate.wave_count
    models.wave_seconds += alternate.wave_seconds
    return [dict(medium=model_name,observable=obs,event=0,
                 max_absolute_difference_s=np.max(abs(picked[:,j]-nominal[:,j])),
                 contrast_rmse_s=rms(contrasts(picked[None,:,j]-nominal[None,:,j])))
            for j,obs in enumerate(OBS)]


def run_cases(models,config,medium,truth,sources,picks,test,draws,out,tables):
    out['S_true_voxels_s_per_km'] = truth
    test_p = test[...,0]
    baseline = score_model(models,models.reference,truth,sources['test'],test_p)
    for radius,locations in draws.items():
        started = time.perf_counter()
        group = out.create_group(f'{radius}_m')
        group['assumed_sources_km'] = locations
        group['observed_training_picks_s'] = picks
        samples = {(m,obs):[] for m in METHODS for obs in OBS}
        draw_errors = {(m,obs):[] for m in METHODS for obs in OBS}
        test_errors = {(m,obs):[] for m in METHODS for obs in OBS}
        for index,positions in enumerate(locations):
            draw = group.create_group(f'draw_{index}')
            for method in METHODS:
                for j,obs in enumerate(OBS):
                    key = (method,obs)
                    fit = draw.create_group(f'{method}_{obs}')
                    labels = dict(medium=medium,radius_m=radius,draw=index,method=method,observable=obs)
                    estimate,summary,history,attempts = invert(models,method,positions,picks[...,j],fit,config)
                    test_error = rms(contrasts(models.predict('eikonal',estimate,sources['test']))-contrasts(test_p))
                    e = errors(estimate,truth,np.ones(len(estimate),dtype=bool))
                    samples[key].append(estimate)
                    draw_errors[key].append(e['relative_error_percent'])
                    test_errors[key].append(test_error)
                    tables['mc_draws'].append(labels | e | summary | dict(eikonal_test_P_rmse_s=test_error))
                    tables['iterations'].extend(labels | row for row in history)
                    tables['line_search'].extend(labels | row for row in attempts)
                    if radius==0:
                        tables['nominal'].append(labels | score_model(models,estimate,truth,sources['test'],test_p) | summary)
        aggregate = group.create_group('summary')
        for (method,obs),values in samples.items():
            summary = summarize(values,truth)
            result = aggregate.create_group(f'{method}_{obs}')
            for key,field in summary.items():
                result[key] = field
            label = (method,obs)
            mean = summary['mean']
            test_score = score_model(models,mean,truth,sources['test'],test_p)
            tables['mc_summary'].append(dict(medium=medium,radius_m=radius,method=method,observable=obs,
                 draws=len(values),mean_draw_relative_error_percent=np.mean(draw_errors[label]),
                 draw_relative_error_std_percent=np.std(draw_errors[label],ddof=1) if len(values)>1 else 0.,
                 rms_voxel_std_s_per_km=np.sqrt(np.mean(summary['std']**2)),
                 empirical_truth_coverage_fraction=np.mean((truth>=summary['p025'])&(truth<=summary['p975'])),
                 mean_draw_eikonal_test_P_rmse_s=np.mean(test_errors[label]),
                 **{f'mean_model_{field}':value for field,value in test_score.items()}))
        elapsed = time.perf_counter()-started
        group.attrs['elapsed_s'] = elapsed
        tables['scenario_runtime'].append(dict(medium=medium,radius_m=radius,draws=len(locations),elapsed_s=elapsed))
        print(f'{medium}, {radius} m: {len(locations)*6} fits in {elapsed:.1f} s',flush=True)
    return dict(medium=medium,**baseline)


def run(prior,config,output,propagate):
    tables = {name:[] for name in ('oracle','event_delays','boundary_checks','previous_P_replay','nominal',
                                   'mc_draws','mc_summary','iterations','line_search','scenario_runtime','reference')}
    started = time.perf_counter()
    temp = output/'results.incomplete.h5'
    with h5py.File(prior,'r') as old, h5py.File(temp,'w') as archive:
        configs = yaml.safe_load(old.attrs['config_yaml']) | config
        models = RayModels(propagate,configs)
        models.stations = old['station_km'][:]
        models.reference = old['S_ref_s_per_km'][:]
        models.threshold = old['fixed_p_threshold'][:]
        archive.attrs.update(config_yaml=yaml.safe_dump(configs),previous_pilot=str(prior.resolve()),
                             pressure_record_source='regenerated with inherited source wavelet, geometry and P thresholds')
        sources = {key:old[f'sources/{key}'][:5 if key=='training' else None] for key in ('training','test')}
        draws = paired_locations(sources['training'],config)
        archive['stations_km'] = models.stations
        archive['reference_s_per_km'] = models.reference
        archive['P_threshold'] = models.threshold
        archive['observable_names'] = np.asarray(OBS,dtype=h5py.string_dtype())
        for split,points in sources.items():
            archive[f'sources/{split}'] = points
        observations = {}
        # Complete all oracle fits before starting any inversion.
        for name in MODELS:
            truth = old[f'truth/{name}/acoustic_grid_s_per_km'][:]
            group = archive.create_group(f'data/{name}')
            group['S_true_fine_s_per_km'] = truth
            observations[name] = {}
            for split,points in sources.items():
                datum = group.create_group(split)
                picks = observations[name][split] = waveform_data(models,points,truth,configs,datum)
                tables['event_delays'].extend(dict(medium=name,split=split,**row) for row in event_diagnostics(picks))
                path = f'observations/{name}/{split}_P_s'
                if path in old:
                    previous = old[path][:]
                    delta = picks[...,0]-previous
                    datum['previous_wave_kernel_P_s'] = previous
                    tables['previous_P_replay'].append(dict(medium=name,split=split,max_abs_s=abs(delta).max(),
                                                           contrast_rmse_s=rms(contrasts(delta))))
            oracle = oracle_check(models,sources['training'],truth,observations[name]['training'],group['training'])
            tables['oracle'].extend(dict(medium=name,**row) for row in oracle)
            tables['boundary_checks'].extend(boundary_check(
                models,configs,truth,sources['training'][0],observations[name]['training'][0],name))
        for filename in ('oracle','event_delays','boundary_checks','previous_P_replay'):
            write_csv(output/f'{filename}.csv',tables[filename])
        archive.flush()
        for name in MODELS:
            truth = old[f'truth/{name}/voxels_s_per_km'][:]
            tables['reference'].append(run_cases(models,configs,name,truth,sources,observations[name]['training'],
                                                 observations[name]['test'],draws,
                                                 archive.create_group(f'inversion/{name}'),tables))
            archive.flush()
            for filename,rows in tables.items():
                write_csv(output/f'{filename}.csv',rows)
        stats = dict(elapsed_s=time.perf_counter()-started,wave_solves=models.wave_count,
                     acoustic_seconds=models.wave_seconds,eikonal_fields=models.eikonal_fields,
                     bent_ray_source_matrices=models.eikonal_matrices,
                     peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
                     hardware='CPU single-threaded acoustic C++ and scikit-fmm')
        archive.attrs.update(stats)
        write_csv(output/'runtime.csv',[stats])
    temp.replace(output/'results.h5')
    print(stats,flush=True)


def main():
    directory = Path(__file__).parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,default=directory/'config.yaml')
    parser.add_argument('--previous',type=Path,default=directory.parent/'wave_kernel_inversion/results/results.h5')
    parser.add_argument('--output',type=Path,default=directory/'results')
    args = parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    if (args.output/'results.h5').exists():
        parser.error('Output already contains a completed pilot. Choose a new --output.')
    config = yaml.safe_load(args.config.read_text())
    with tempfile.TemporaryDirectory() as binary:
        run(args.previous,config,args.output,compile_solver(binary))
    from .visualization import plots
    plots(args.output)


if __name__=='__main__':
    main()
