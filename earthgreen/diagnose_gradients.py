"""Read-only gradient diagnostics: python -m earthgreen.diagnose_gradients RUN_DIR."""
import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from .data import load_rays, station_pairs
from .model import EarthGreenNet, cross_loss


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def objective_terms(model, groups, tensors):
    """Use the production physics and losses, preserving event summation order."""
    cross = model.a.sum() * 0
    for group in groups.values():
        event_loss = model.a.sum() * 0
        kernels = {}
        for r1, r2, i, j in group:
            for ray in (r1, r2):
                if id(ray) not in kernels:
                    indices, lengths, frequencies, _ = tensors[id(ray)]
                    kernels[id(ray)] = model(indices, lengths, frequencies)
            d1, d2 = tensors[id(r1)][3], tensors[id(r2)][3]
            event_loss = event_loss + cross_loss(d1[i], d2[j], kernels[id(r1)][i], kernels[id(r2)][j], reduction='sum')
        cross = cross + event_loss
    spatial, prior = model.regularization(reduction='sum')
    return cross, spatial, prior


def analyze(model, groups, tensors, counts, weights):
    before = {key: value.clone() for key, value in model.state_dict().items()}
    cross, spatial, prior = objective_terms(model, groups, tensors)
    results, gradients = {}, {}
    for reduction, denominators in (
            ('sum', (1, 1, 1)),
            ('mean', (counts['paired_frequency_samples'], counts['directed_neighbor_edges'], counts['prior_voxels']))):
        # MEAN is diagnostic only: average each term over its own summands.
        c, s, p = [loss / denominator if denominator else loss * 0
                   for loss, denominator in zip((cross, spatial, prior), denominators)]
        terms = dict(cross=c, spatial=s, prior=p,
                     weighted_spatial=weights[0] * s, weighted_prior=weights[1] * p)
        terms['total'] = c + terms['weighted_spatial'] + terms['weighted_prior']
        grads = {key: torch.autograd.grad(value, model.a, retain_graph=True)[0].detach()
                 for key, value in terms.items()}
        for key, value in terms.items():
            if not torch.isfinite(value) or not torch.isfinite(grads[key]).all():
                raise ValueError(f'Nonfinite {reduction}/{key}')
        torch.testing.assert_close(grads['total'], grads['cross'] + grads['weighted_spatial'] + grads['weighted_prior'])
        norms = {key: float(grad.norm()) for key, grad in grads.items()}
        ratios = {key + '_over_cross': norms[key] / norms['cross'] if norms['cross'] else None
                  for key in ('weighted_spatial', 'weighted_prior')}
        cosines = {}
        for key in ('weighted_spatial', 'weighted_prior'):
            divisor = norms['cross'] * norms[key]
            cosines[key + '_vs_cross'] = float(torch.dot(grads[key], grads['cross'])) / divisor if divisor else None
        results[reduction] = dict(loss={key: float(value.detach()) for key, value in terms.items()},
                                  gradient_l2=norms, ratios=ratios, gradient_cosines=cosines,
                                  gradient_nonzero_parameters={key: int(torch.count_nonzero(g)) for key, g in grads.items()})
        gradients[reduction] = {key: g.numpy().copy() for key, g in grads.items()}
    for key in gradients['sum']:
        denominator = {'cross': counts['paired_frequency_samples'], 'spatial': counts['directed_neighbor_edges'],
                       'prior': counts['prior_voxels'], 'weighted_spatial': counts['directed_neighbor_edges'],
                       'weighted_prior': counts['prior_voxels']}.get(key)
        if denominator:
            np.testing.assert_allclose(gradients['mean'][key], gradients['sum'][key] / denominator, rtol=1e-10, atol=1e-12)
    assert model.a.grad is None
    for key, value in model.state_dict().items():
        assert torch.equal(value, before[key]), f'Modified model state: {key}'
    return results, gradients


def table(headers, rows):
    return '\n'.join(['| ' + ' | '.join(headers) + ' |', '| ' + ' | '.join(['---'] * len(headers)) + ' |'] +
                     ['| ' + ' | '.join(str(cell) for cell in row) + ' |' for row in rows])


def write_report(output, report):
    states = report['states']
    labels = ('cross', 'spatial', 'prior', 'weighted_spatial', 'weighted_prior', 'total')
    sections = ['# EarthGreen-Net gradient diagnostics',
                'No training was performed. All derivatives are with respect to the float64 logits `a_k` on CPU. '
                'The final checkpoint is evaluated after the final training update; the last history entry describes the state before that update.',
                '## Reproducibility', report['reproducibility']['assessment'],
                'The checkpoint supplies the original bounds, reference profile, edges and final logits. '
                'Initial logits are reconstructed with the production constructor: `logit((s_ref-s_min)/(s_max-s_min))`. '
                'No random initialization is involved. The current HDF5 is read with the production loader. '
                'Historical input/source hashes were not saved, so historical byte identity cannot be proven. '
                'Current input, checkpoint and source SHA-256 hashes are recorded in results.json.',
                '## Counts and reductions',
                table(['Quantity', 'Count'], list(report['counts'].items())),
                'Current production terms use MEAN; SUM below is a raw diagnostic comparison. Cross sums squared complex residuals over station-pair/common-frequency '
                'samples (not independent real/imaginary scalars). Spatial sums directed neighbor edges, counting each unordered '
                'pair twice. Prior sums all represented voxels, including any without data-term sensitivity.',
                'MEAN divides cross by paired frequency samples, spatial by directed edges, and prior by voxels. '
                'This is a global per-summand mean, not an event-balanced mean. Averaging the undirected spatial pairs gives '
                'the same spatial mean because both the sum and count halve. Weighted terms retain the saved coefficients.',
                f"Saved coefficients: lambda_spatial={report['weights']['spatial']}, lambda_prior={report['weights']['prior']}."]
    for reduction in ('sum', 'mean'):
        sections += [f'## {reduction.upper()} losses and gradient L2 norms',
                     table(['Term', 'Initial loss', 'Final loss', 'Initial gradient L2', 'Final gradient L2'],
                           [[key] + [f'{states[state][reduction][metric][key]:.10g}'
                                     for metric in ('loss', 'gradient_l2') for state in ('initial', 'trained')]
                            for key in labels]),
                     table(['Weighted gradient / cross gradient', 'Initial', 'Final'],
                           [[key] + [f'{states[state][reduction]["ratios"][key]:.8g}'
                                     if states[state][reduction]['ratios'][key] is not None else 'undefined'
                                     for state in ('initial', 'trained')]
                            for key in states['initial'][reduction]['ratios']])]
    sections += ['## Interpretation',
                 f"At the final state, weighted spatial/cross gradient L2 = "
                 f"{states['trained']['sum']['ratios']['weighted_spatial_over_cross']:.8g}, and weighted prior/cross = "
                 f"{states['trained']['sum']['ratios']['weighted_prior_over_cross']:.8g}. "
                 'Thus the regularizers contribute very little to the global raw gradient norm at the measured states. '
                 'If stronger global regularization is desired, coefficient selection needs reconsideration; '
                 'per-summand normalization with unchanged coefficients is insufficient by itself.',
                 f"Only {report['counts']['cross_voxels']} of {report['counts']['represented_voxels']} voxels have "
                 f"positive ray-length support in the cross term. The remaining "
                 f"{report['counts']['represented_voxels'] - report['counts']['cross_voxels']} voxels receive direct "
                 'gradients only from regularization. Small global norms therefore do not imply an absence of local '
                 'influence, especially with coordinate-wise Adam scaling.',
                 'At initialization the prior loss and its gradient are exactly zero because slowness equals the reference. '
                 'Increasing its coefficient cannot change this initial gradient. The spatial term need not vanish: '
                 'the depth-dependent reference profile has differences between neighboring layers.',
                 'The total gradient is differentiated directly with autograd and verified against the vector sum of '
                 'the three weighted gradients. Its norm is not the sum of the component norms. Gradient vectors, '
                 'cosines and the numbers of nonzero gradient coordinates are also saved.',
                 'MEAN changes the relative weights: with the same coefficients the spatial/cross gradient ratio is '
                 'multiplied by N_cross/N_edges, and prior/cross by N_cross/N_voxels. '
                 'Changing to MEAN alone does not ensure balanced gradients. To preserve the original SUM gradient direction '
                 '(up to a common 1/N_cross factor), use lambda_spatial_mean=lambda_spatial*N_edges/N_cross and '
                 'lambda_prior_mean=lambda_prior*N_voxels/N_cross.',
                 table(['Coefficient preserving SUM direction under MEAN', 'Value'],
                       [[key, f'{value:.10g}'] for key, value in report['equivalent_mean_weights'].items()]),
                 'A coefficient that would make one regularizer gradient norm equal to the cross gradient norm at a '
                 'single state is shown below. These are scale diagnostics, not recommended hyperparameters; the prior '
                 'value is undefined at initialization. Spatial smoothness and closeness to a layered reference may '
                 'compete, and equal gradient norms are not an objective in themselves.',
                 table(['Reduction / state', 'Spatial coefficient for equal norm', 'Prior coefficient for equal norm'],
                       [[f'{red} / {state}'] + [f'{report["equal_norm_weights"][state][red][key]:.8g}'
                                              if report['equal_norm_weights'][state][red][key] is not None else 'undefined'
                                              for key in ('spatial', 'prior')]
                        for red in ('sum', 'mean') for state in ('initial', 'trained')]),
                 'Endpoint gradients show instantaneous influence only. They cannot establish the entire training '
                 'trajectory or the effect on Adam updates, which depend on gradient history and adaptive scaling. '
                 'Any coefficient decision should also examine spatial structure, deviation from the reference and '
                 'held-out data fit. No physical kernel, production loss, checkpoint, or trained parameter was changed.',
                 '## Figures', '![Losses and gradients](losses_and_gradients.png)',
                 '![Gradient ratios](gradient_ratios.png)']
    (output / 'report.md').write_text('\n\n'.join(sections) + '\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    x = np.arange(len(labels))
    fig, axes = plt.subplots(2, 2, figsize=(15, 10), constrained_layout=True)
    for row, reduction in enumerate(('sum', 'mean')):
        for col, metric in enumerate(('loss', 'gradient_l2')):
            ax = axes[row, col]
            for offset, state in ((-.19, 'initial'), (.19, 'trained')):
                values = [states[state][reduction][metric][key] for key in labels]
                ax.bar(x + offset, [v if v > 0 else np.nan for v in values], width=.38, label=state)
                for xpos, value in zip(x + offset, values):
                    if value == 0:
                        ax.text(xpos, .02, '0', transform=ax.get_xaxis_transform(), ha='center')
            ax.set_yscale('log')
            ax.set_xticks(x, [label.replace('_', '\n') for label in labels], fontsize=9)
            ax.set_title(f'{reduction.upper()} / {metric}')
            ax.legend()
            ax.grid(axis='y', alpha=.2)
    fig.savefig(output / 'losses_and_gradients.png', dpi=180)
    fig.savefig(output / 'losses_and_gradients.pdf')
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    for ax, reduction in zip(axes, ('sum', 'mean')):
        for label in ('weighted_spatial_over_cross', 'weighted_prior_over_cross'):
            values = [states[state][reduction]['ratios'][label] for state in ('initial', 'trained')]
            ax.plot([0, 1], [v if v and v > 0 else np.nan for v in values], 'o-', label=label.replace('_over_cross', ''))
            if values[0] == 0:
                ax.text(.02, .04, 'Initial prior ratio = 0', transform=ax.transAxes)
        ax.set_yscale('log')
        ax.axhline(1, color='gray', linestyle='--', label='equal gradient norm')
        ax.set_xticks([0, 1], ['initial', 'trained'])
        ax.set_title(reduction.upper())
        ax.set_ylabel('Weighted regularizer gradient L2 / cross gradient L2')
        ax.legend(fontsize=8)
        ax.grid(alpha=.2)
    fig.savefig(output / 'gradient_ratios.png', dpi=180)
    fig.savefig(output / 'gradient_ratios.pdf')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('--output', type=Path, help='Default: input HDF5 directory/outputs/gradient_analysis_RUN_NAME')
    args = parser.parse_args()
    run = args.run.resolve()
    checkpoint = torch.load(run / 'checkpoint.pt', map_location='cpu', weights_only=False)
    config = checkpoint['configuration']
    output = (args.output or Path(config['file']).resolve().parent / 'outputs' / f'gradient_analysis_{run.name}').resolve()
    if output == run or run in output.parents:
        parser.error('Diagnostic output must be outside the original training run')
    protected = [path for path in run.iterdir() if path.is_file()]
    hashes_before = {str(path): sha256(path) for path in protected}
    state = checkpoint['model']
    rays, ids, xyz, edges = load_rays(Path(config['file']), config['max_events'])
    np.testing.assert_array_equal(ids, checkpoint['voxel_ids'])
    np.testing.assert_array_equal(xyz, checkpoint['coordinates_km'])
    np.testing.assert_array_equal(edges, state['edges'].numpy())
    events, groups = defaultdict(list), defaultdict(list)
    for ray in rays:
        events[ray.event].append(ray)
    for event in events.values():
        for pair in station_pairs(event):
            groups[pair[0].event].append(pair)
    pairs = [pair for group in groups.values() for pair in group]
    if not pairs:
        raise ValueError('No valid data-term samples')
    active_rays = {id(ray): ray for pair in pairs for ray in pair[:2]}
    cross_voxels = {int(index) for ray in active_rays.values()
                    for index, length in zip(ray.indices, ray.lengths) if length > 0}
    unique_samples = {(id(ray), int(index)) for r1, r2, i, j in pairs for ray, indices in ((r1, i), (r2, j)) for index in indices}
    counts = dict(loaded_events=len(events), cross_events=len(groups), loaded_rays=len(rays),
                  cross_rays=len(active_rays), station_pairs=len(pairs),
                  paired_frequency_samples=sum(len(pair[2]) for pair in pairs),
                  unique_ray_frequency_observations=len(unique_samples),
                  directed_neighbor_edges=len(edges),
                  unordered_neighbor_pairs=len({tuple(sorted(edge)) for edge in edges.tolist()}),
                  represented_voxels=len(ids), cross_voxels=len(cross_voxels),
                  spatial_voxels=len(np.unique(edges)), prior_voxels=len(ids))
    tensors = {id(ray): tuple(torch.from_numpy(array) for array in
                             (ray.indices, ray.lengths, ray.frequencies, ray.phase)) for ray in active_rays.values()}
    weights = (config['lambda_spatial'], config['lambda_prior'])
    results, all_gradients = {}, {}
    for name in ('initial', 'trained'):
        model = EarthGreenNet(state['s_min'].clone(), state['s_max'].clone(), state['s_ref'].clone(), state['edges'].clone())
        if name == 'trained':
            model.load_state_dict(state)
        results[name], gradients = analyze(model, groups, tensors, counts, weights)
        all_gradients.update({f'{name}_{reduction}_{term}': grad for reduction, terms in gradients.items() for term, grad in terms.items()})
        print(json.dumps({name: results[name]}), flush=True)
    history = json.loads((run / 'history.json').read_text())
    recorded_reduction = config.get('loss_reduction', 'sum')
    differences = {key: results['initial'][recorded_reduction]['loss'][key] - history[0][key] for key in ('cross', 'spatial', 'prior', 'total')}
    for key, difference in differences.items():
        np.testing.assert_allclose(results['initial'][recorded_reduction]['loss'][key], history[0][key], rtol=1e-12, atol=1e-12)
    with np.load(run / 'slowness.npz') as saved:
        np.testing.assert_array_equal(model.slowness().detach().numpy(), saved['slowness_s_per_km'])
    equal = {name: {red: {key: values['gradient_l2']['cross'] / values['gradient_l2'][key]
                         if values['gradient_l2'][key] else None for key in ('spatial', 'prior')}
                    for red, values in reductions.items()} for name, reductions in results.items()}
    hashes_after = {str(path): sha256(path) for path in protected}
    assert hashes_before == hashes_after, 'Original run files changed'
    report = dict(counts=counts, weights=dict(spatial=weights[0], prior=weights[1]), states=results,
                  equal_norm_weights=equal,
                  equivalent_mean_weights=dict(spatial=weights[0] * len(edges) / counts['paired_frequency_samples'],
                                               prior=weights[1] * len(ids) / counts['paired_frequency_samples']),
                  reproducibility=dict(assessment='The reconstructed initial losses match the recorded first epoch within rtol=1e-12, atol=1e-12. '
                                                  'Voxel IDs, coordinates and edges match the checkpoint exactly; final slowness matches the saved NPZ exactly.',
                                       initial_loss_differences=differences, original_run_hashes_unchanged=True),
                  provenance=dict(python=__import__('sys').version, torch=torch.__version__, numpy=np.__version__, device='cpu',
                                  dtype='float64/complex128', configuration=config, run_file_sha256=hashes_before,
                                  input_sha256=sha256(config['file']),
                                  source_sha256={str(path): sha256(path) for path in (Path(__file__), Path(__file__).with_name('model.py'), Path(__file__).with_name('data.py'))}))
    output.mkdir(parents=True, exist_ok=True)
    (output / 'results.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    np.savez(output / 'gradients.npz', voxel_id=np.asarray(ids), xyz_km=xyz, **all_gradients)
    with (output / 'comparison.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['state', 'reduction', 'term', 'loss', 'gradient_l2'])
        for name, reductions in results.items():
            for reduction, values in reductions.items():
                for term in values['loss']:
                    writer.writerow([name, reduction, term, values['loss'][term], values['gradient_l2'][term]])
    write_report(output, report)
    print(f'Diagnostics saved: {output}', flush=True)


if __name__ == '__main__':
    main()
