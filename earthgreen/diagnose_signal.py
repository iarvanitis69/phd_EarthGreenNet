"""Read-only gradient, data sensitivity and sigmoid diagnostics for a managed run."""
import argparse
from datetime import datetime
import json
from pathlib import Path
import sqlite3

import numpy as np
import torch

from .data import load_rays
from .diagnose_gradients import sha256, table
from .model import EarthGreenNet
from .tune import evaluate, event_cross
from .workflow import prepare_observations


def cosine(first, second):
    denominator = np.linalg.norm(first)*np.linalg.norm(second)
    return float(np.dot(first,second)/denominator) if denominator else None


def distribution(values):
    values = np.asarray([value for value in values if value is not None],dtype=float)
    if not values.size:
        return None
    return dict(zip(('min','p10','median','p90','max'),map(float,np.quantile(values,[0,.1,.5,.9,1]))))


def event_gradients(model, groups, tensors):
    losses, counts, gradients = [], [], []
    for pairs in groups.values():
        value = event_cross(model,pairs,tensors)
        gradient = torch.autograd.grad(value,model.a)[0].detach().numpy().copy()
        if not np.isfinite(gradient).all() or not torch.isfinite(value):
            raise ValueError('Nonfinite cross loss or gradient')
        losses.append(float(value.detach()))
        counts.append(sum(len(pair[2]) for pair in pairs))
        gradients.append(gradient)
    assert model.a.grad is None
    return np.asarray(losses),np.asarray(counts),np.asarray(gradients)


def aggregate(losses, counts, gradients, indices):
    indices = np.asarray(indices,dtype=int)
    denominator = int(counts[indices].sum())
    vector = gradients[indices].sum(axis=0)/denominator
    return dict(events=len(indices),samples=denominator,cross=float(losses[indices].sum()/denominator),
        gradient_l2=float(np.linalg.norm(vector)),nonzero=int(np.count_nonzero(vector)),
        max_abs=float(np.max(np.abs(vector))),abs_distribution=distribution(np.abs(vector))),vector


def sigmoid_diagnostics(model, initial_a):
    with torch.no_grad():
        z = model.a+model.reference_logit
        probability = torch.sigmoid(z)
        derivative = probability*(1-probability)
        width = model.s_max-model.s_min
        physical_fraction = (model.slowness()-model.s_min)/width
        np.testing.assert_allclose(physical_fraction.numpy(),probability.numpy(),rtol=0,atol=2e-15)
        report = dict(a=distribution(model.a.numpy()),effective_logit=distribution(z.numpy()),
            sigmoid=distribution(probability.numpy()),sigmoid_derivative=distribution(derivative.numpy()),
            ds_da=distribution((width*derivative).numpy()),
            exact_zero_derivative=int(torch.count_nonzero(derivative == 0)),
            sigmoid_derivative_below_1e_3=int(torch.count_nonzero(derivative < 1e-3)),
            voxels_near_bounds={str(threshold):int(torch.count_nonzero(
                (physical_fraction <= threshold)|(physical_fraction >= 1-threshold)))
                for threshold in (.01,.001,.000001)},
            a_changed_from_initial=int(torch.count_nonzero(torch.abs(model.a-torch.as_tensor(initial_a)) > 1e-12)),
            delta_a_l2=float(torch.linalg.vector_norm(model.a-torch.as_tensor(initial_a))),
            voxels=model.a.numel())
    return report


def finite_difference(model, groups, tensors, gradient):
    norm = np.linalg.norm(gradient)
    if not norm:
        return []
    direction = torch.from_numpy(gradient/norm)
    original = model.a.detach().clone()
    rows = []
    try:
        with torch.no_grad():
            for epsilon in (1e-4,1e-5):
                model.a.copy_(original+epsilon*direction)
                positive = evaluate(model,groups,tensors)['cross_mean']
                model.a.copy_(original-epsilon*direction)
                negative = evaluate(model,groups,tensors)['cross_mean']
                difference = (positive-negative)/(2*epsilon)
                rows.append(dict(epsilon=epsilon,autograd_directional=float(norm),
                    finite_difference=difference,relative_error=abs(difference-norm)/norm))
    finally:
        with torch.no_grad():
            model.a.copy_(original)
    return rows


def bootstrap_diagnostics(gradients, counts, global_gradient, seed=42, draws=200):
    rng = np.random.default_rng(seed)
    vectors = []
    for _ in range(draws):
        indices = rng.integers(len(counts),size=len(counts))
        vectors.append(gradients[indices].sum(axis=0)/counts[indices].sum())
    vectors = np.asarray(vectors)
    error = float(np.linalg.norm(vectors.std(axis=0,ddof=1)))
    cosines = [cosine(vector,global_gradient) for vector in vectors]
    return dict(draws=draws,cluster='whole event; bootstrap resamples only training events',
        gradient_standard_error_l2=error,
        gradient_norm_over_standard_error=float(np.linalg.norm(global_gradient)/error) if error else None,
        cosine_with_full_gradient=distribution(cosines))


def analyze_state(model, checkpoint, initial_a, groups, tensors, datasets, arrays, label):
    before = {key:value.clone() for key,value in model.state_dict().items()}
    names = list(groups)
    positions = {event:i for i,event in enumerate(names)}
    losses,counts,gradients = event_gradients(model,groups,tensors)
    report = dict(data={},sigmoid=sigmoid_diagnostics(model,initial_a))
    vectors = {}
    for split,events in (('training',datasets['training']),('validation',datasets['validation']),
                         ('pilot_subset',datasets['exploration'])):
        report['data'][split],vectors[split] = aggregate(losses,counts,gradients,[positions[event] for event in events])
        arrays[label+'_'+split+'_cross_gradient'] = vectors[split]
    train_indices = np.asarray([positions[event] for event in datasets['training']])
    train_gradients,train_counts = gradients[train_indices],counts[train_indices]
    arrays[label+'_event_cross_sum_gradients'] = gradients
    rng = np.random.default_rng(42)
    shards = np.array_split(rng.permutation(len(train_indices)),8)
    shard_vectors = []
    for shard in shards:
        _,vector = aggregate(losses,counts,gradients,train_indices[shard])
        shard_vectors.append(vector)
    report['data_sensitivity'] = dict(
        train_validation_cosine=cosine(vectors['training'],vectors['validation']),
        train_pilot_subset_cosine=cosine(vectors['training'],vectors['pilot_subset']),
        train_validation_gradient_difference_l2=float(np.linalg.norm(vectors['training']-vectors['validation'])),
        eight_disjoint_training_shards=dict(
            gradient_norms=[float(np.linalg.norm(g)) for g in shard_vectors],
            pairwise_cosines=distribution([cosine(a,b) for i,a in enumerate(shard_vectors) for b in shard_vectors[i+1:]])),
        bootstrap=bootstrap_diagnostics(train_gradients,train_counts,vectors['training']))
    train = {event:groups[event] for event in datasets['training']}
    report['finite_difference'] = finite_difference(model,train,tensors,vectors['training'])
    # Repeat the same small fixed subset to distinguish data sensitivity from numerical randomness.
    repeat_names = datasets['training'][:16]
    repeat_groups = {name:groups[name] for name in repeat_names}
    _,_,repeated = event_gradients(model,repeat_groups,tensors)
    expected = gradients[[positions[name] for name in repeat_names]]
    report['same_data_repeat_max_abs_error'] = float(np.max(np.abs(repeated-expected)))
    indices = checkpoint['prior_indices'].to('cpu')
    spatial,prior = model.regularization(prior_indices=indices)
    regularizers = dict(spatial=spatial,prior=prior)
    reg_gradients = {name:torch.autograd.grad(value,model.a,retain_graph=True)[0].numpy().copy()
                     for name,value in regularizers.items()}
    weights = (checkpoint['lambda1'],checkpoint['lambda2'])
    total = vectors['training']+weights[0]*reg_gradients['spatial']+weights[1]*reg_gradients['prior']
    report['training_objective'] = dict(weights=dict(lambda1=weights[0],lambda2=weights[1]),
        spatial_loss=float(spatial.detach()),prior_loss=float(prior.detach()),
        directed_edges=len(model.edges),prior_voxels=len(indices),
        cross_gradient_l2=report['data']['training']['gradient_l2'],
        spatial_gradient_l2=float(np.linalg.norm(reg_gradients['spatial'])),
        prior_gradient_l2=float(np.linalg.norm(reg_gradients['prior'])),
        weighted_spatial_gradient_l2=float(np.linalg.norm(weights[0]*reg_gradients['spatial'])),
        weighted_prior_gradient_l2=float(np.linalg.norm(weights[1]*reg_gradients['prior'])),
        total_gradient_l2=float(np.linalg.norm(total)),
        weighted_spatial_cross_cosine=cosine(reg_gradients['spatial']*weights[0],vectors['training']),
        weighted_prior_cross_cosine=cosine(reg_gradients['prior']*weights[1],vectors['training']),
        total_cross_cosine=cosine(total,vectors['training']))
    report['training_objective']['total_validation_cross_cosine'] = cosine(total,vectors['validation'])
    for name,value in reg_gradients.items():
        arrays[label+'_'+name+'_gradient'] = value
    arrays[label+'_total_gradient'] = total
    support = np.zeros(model.a.numel(),dtype=bool)
    differential_support = support.copy()
    for pairs in train.values():
        for first,second,_,_ in pairs:
            support[first.indices[first.lengths > 0]] = True
            support[second.indices[second.lengths > 0]] = True
            difference = np.zeros(model.a.numel())
            np.add.at(difference,first.indices,first.lengths)
            np.add.at(difference,second.indices,-second.lengths)
            differential_support |= np.abs(difference) > 1e-12
    report['support'] = dict(training_ray_voxels=int(support.sum()),
        zero_gradient_on_supported_voxels=int(np.count_nonzero(vectors['training'][support] == 0)),
        potential_differential_ray_voxels=int(differential_support.sum()),
        zero_gradient_on_differential_ray_voxels=int(np.count_nonzero(vectors['training'][differential_support] == 0)),
        abs_gradient_on_supported_voxels=distribution(np.abs(vectors['training'][support])))
    for name,value in model.state_dict().items():
        assert torch.equal(value,before[name]),f'Diagnostic changed in-memory model state: {name}'
    assert model.a.grad is None
    return report


def save_figures(output, results, arrays):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    labels = list(results['states'])
    fig,axes = plt.subplots(1,3,figsize=(15,4),layout='constrained')
    for split in ('training','validation','pilot_subset'):
        axes[0].plot(labels,[results['states'][label]['data'][split]['gradient_l2'] for label in labels],'o-',label=split)
    axes[0].set(yscale='log',ylabel='Cross gradient L2'); axes[0].legend()
    for label in labels:
        axes[1].plot(np.sort(np.abs(arrays[label+'_training_cross_gradient']))[::-1],label=label)
    axes[1].set(yscale='log',xlabel='Voxel rank',ylabel='Absolute training cross gradient'); axes[1].legend()
    for label in labels:
        g=arrays[label+'_training_cross_gradient'];v=arrays[label+'_validation_cross_gradient']
        axes[2].scatter(g,v,s=12,alpha=.5,label=label)
    axes[2].set(xlabel='Training cross gradient',ylabel='Validation cross gradient')
    axes[2].axhline(0,color='gray',lw=.5);axes[2].axvline(0,color='gray',lw=.5);axes[2].legend()
    fig.savefig(output/'gradient_signal.png',dpi=180);plt.close(fig)


def write_report(output, results):
    states = results['states']
    sections = ['# Gradient signal and sigmoid diagnostics',
        'Read-only analysis on CPU float64: saved initialization, final Pilot, and the best validation checkpoint '
        f"of completed Optuna trial {results['best_trial']}. No training, optimizer or test-phase evaluation. "
        'Protected checkpoints, input and run files were verified unchanged.',
        '## Cross gradients with respect to a_k',
        table(['State','Dataset','Events','Pair-frequency samples','Cross mean','Gradient L2','Nonzero coordinates'],
            [[label,split,row['events'],row['samples'],f"{row['cross']:.10g}",f"{row['gradient_l2']:.8g}",row['nonzero']]
             for label,state in states.items() for split,row in state['data'].items()]),
        '## Weighted training gradients',
        'Cross and total gradients in this table use the same full training events for every state. '
        'Each state uses its saved stage-specific training edges, prior indices and coefficients. '
        'Initial state uses Optuna masks and coefficients; its prior gradient is zero by construction. '
        'Total is the vector sum of the cross and weighted regularizer autograd gradients.',
        table(['State','Cross L2','Weighted spatial L2','Weighted prior L2','Total L2'],
            [[label]+[f"{state['training_objective'][key]:.8g}" for key in
                ('cross_gradient_l2','weighted_spatial_gradient_l2','weighted_prior_gradient_l2','total_gradient_l2')]
             for label,state in states.items()]),
        '## Sigmoid and physical bounds',
        'a_k is unbounded. Saturation depends on z=a_k+reference_logit, not a_k alone. '
        'Physical bounds apply to slowness. Distances below are relative to the local slowness interval width.',
        table(['State','a min','a max','Sigmoid min','Sigmoid max','Min sigmoid derivative','Within 0.1% of either bound','Changed a coordinates'],
            [[label,*[f'{value:.8g}' for value in (state['sigmoid']['a']['min'],state['sigmoid']['a']['max'],
                state['sigmoid']['sigmoid']['min'],state['sigmoid']['sigmoid']['max'],state['sigmoid']['sigmoid_derivative']['min'])],
                state['sigmoid']['voxels_near_bounds']['0.001'],state['sigmoid']['a_changed_from_initial']]
             for label,state in states.items()]),
        '## Data sensitivity and event-sampling uncertainty',
        'Cosine +1 means aligned, 0 orthogonal, -1 opposite. Disjoint training shards have different events and geometry. '
        'The bootstrap resamples whole training events 200 times and measures variability of the mean cross gradient. '
        'A norm/error ratio near or below one indicates substantial event-sampling uncertainty; it does not prove that '
        'the physical signal is pure noise or identify preprocessing errors.',
        table(['State','Training/validation cosine','Train/pilot cosine','Gradient norm / bootstrap standard error L2','Same-data repeat max error'],
            [[label,*[f'{value:.8g}' if value is not None else 'undefined' for value in (
                state['data_sensitivity']['train_validation_cosine'],state['data_sensitivity']['train_pilot_subset_cosine'],
                state['data_sensitivity']['bootstrap']['gradient_norm_over_standard_error'])],state['same_data_repeat_max_abs_error']]
             for label,state in states.items()]),
        '## Numerical derivative verification',
        'Centered finite differences use copies of in-memory parameters along the full training cross gradient direction; '
        'the original parameter values are restored exactly. No optimizer step is taken.',
        table(['State','Epsilon','Autograd directional derivative','Finite difference','Relative error'],
            [[label,row['epsilon'],f"{row['autograd_directional']:.10g}",f"{row['finite_difference']:.10g}",f"{row['relative_error']:.6g}"]
             for label,state in states.items() for row in state['finite_difference']]),
        'Absolute gradient norms depend on units, averaging and geometry; no universal healthy norm threshold exists. '
        'These are endpoint diagnostics, not measurements of every historical epoch or of the exact next Adam update. '
        'The bootstrap is not an independent test of generalization.',
        '![Gradient diagnostics](gradient_signal.png)',
        'Full distributions, support counts and provenance: results.json. Gradient vectors: gradient_vectors.npz.']
    (output/'report.md').write_text('\n\n'.join(sections)+'\n',encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path)
    parser.add_argument('--output',type=Path)
    args = parser.parse_args()
    root = args.run.resolve()
    manifest = json.loads((root/'run.json').read_text())
    datasets = json.loads((root/'datasets.json').read_text())
    source,geometry = Path(datasets['input_file']),Path(datasets['velocity_config'])
    assert sha256(source) == manifest['steps']['pilot']['context']['input']
    assert sha256(geometry) == manifest['steps']['pilot']['context']['velocity_configuration']
    with sqlite3.connect((root/'optuna/study.sqlite3').as_uri()+'?mode=ro',uri=True) as db:
        identity,number,score = db.execute("SELECT t.trial_id,t.number,v.value FROM trials t JOIN trial_values v USING(trial_id) WHERE t.state='COMPLETE' ORDER BY v.value,t.number LIMIT 1").fetchone()
    paths = dict(pilot=root/'pilot_training/checkpoint.pt',
                 optuna=root/'optuna'/f'trial_{number:03d}'/'best_checkpoint.pt')
    initial_path = root/'pilot_training/initial_state.npz'
    from .configuration import config_path
    protected = [source,geometry,root/'datasets.json',root/'run.json',config_path(root),initial_path,*paths.values()]
    fingerprints = {str(path):sha256(path) for path in protected}
    rays,ids,xyz,edges = load_rays(source,event_ids=datasets['training']+datasets['validation'],geometry_config=geometry)
    groups,tensors = prepare_observations(rays,datasets['training']+datasets['validation'],'cpu')
    with np.load(initial_path) as saved:
        np.testing.assert_array_equal(saved['voxel_id'],ids)
        initial_a = saved['a'].copy()
        initial_slowness = saved['slowness_s_per_km'].copy()
    results = dict(best_trial=number,best_validation_cross=score,voxel_ids=list(ids),event_order=list(groups),
        reductions='Production MEAN. Cross divided by pair-frequency observations, spatial by saved directed edges, prior by saved training prior_indices.',
        initial_state='Saved pilot initial_state.npz logits; Optuna checkpoint geometry, regularization mask and weights.',
        note='No optimizer or training. Bootstrap measures event-sampling variability, not proof of signal or noise. Sigmoid uses effective logit a + reference_logit.',
        provenance=fingerprints,states={})
    results['software'] = dict(torch=torch.__version__,numpy=np.__version__,device='cpu',dtype='float64',
        source_hashes={name:sha256(Path(__file__).with_name(name)) for name in
            ('diagnose_signal.py','model.py','data.py','compact.py','tune.py','workflow.py')})
    arrays = {}
    for label in ('initial','pilot','optuna'):
        checkpoint = torch.load(paths['pilot' if label=='pilot' else 'optuna'],map_location='cpu',weights_only=False)
        np.testing.assert_array_equal(checkpoint['voxel_ids'],ids)
        np.testing.assert_allclose(checkpoint['coordinates_km'],xyz,rtol=0,atol=1e-8)
        state = checkpoint['model']
        model = EarthGreenNet(state['s_min'],state['s_max'],state['s_ref'],state['edges'],reference_centered=True)
        model.load_state_dict(state)
        model.eval()
        if label == 'initial':
            with torch.no_grad():
                model.a.copy_(torch.from_numpy(initial_a))
            np.testing.assert_allclose(model.slowness().detach().numpy(),initial_slowness,rtol=0,atol=1e-15)
        print('Analyzing',label,flush=True)
        results['states'][label] = analyze_state(model,checkpoint,initial_a,groups,tensors,datasets,arrays,label)
    assert fingerprints == {str(path):sha256(path) for path in protected}
    results['protected_files_unchanged'] = True
    output = args.output or root/'diagnostics'/('gradient_signal_'+datetime.now().astimezone().strftime('%Y-%m-%d_%H-%M-%S'))
    output.mkdir(parents=True,exist_ok=False)
    (output/'results.json').write_text(json.dumps(results,indent=2,allow_nan=False)+'\n')
    np.savez(output/'gradient_vectors.npz',**arrays)
    save_figures(output,results,arrays)
    write_report(output,results)
    print('Saved:',output,flush=True)


if __name__ == '__main__':
    main()
