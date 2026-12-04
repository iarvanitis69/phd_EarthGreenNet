"""Fit phase-only station pairs from the published pilot set.

Run with python -m earthgreen.dispersion_diagnostic PREPROCESSING --output DIR.
Use --all-pilot for all published pilot pairs, or --event and --stations to
select one pair. Use --self-test to run a synthetic recovery check.
"""
import argparse
import csv
from functools import lru_cache
import hashlib
from itertools import product
import json
from pathlib import Path

import h5py
import numpy as np
import optuna
import yaml

BANDS = ((.5, 2), (2, 5), (5, 10), (10, 20), (20, 25), (25, 30), (.5, 30))
REFERENCE_HZ = 4.0
EXPERIMENTS = dict(original='Original', delay='Time delay only', dispersion='Delay and dispersion')
DEFAULTS = dict(delay_offsets_seconds=[-1., 1.], delta_t_star_seconds=[-.5, .5],
                min_common_frequencies=5, samples_per_cycle=8, refine_basins=4,
                refine_steps=15, convergence_loss_tolerance=1e-6)


def settings(path):
    document = yaml.safe_load(path.read_text()) or {}
    if not isinstance(document, dict):
        raise ValueError('YAML configuration must be a mapping')
    section = document.get('dispersion_diagnostic', {})
    if not isinstance(section, dict) or set(section) - DEFAULTS.keys():
        raise ValueError('Invalid dispersion_diagnostic configuration keys')
    config = DEFAULTS | section
    for key in ('delay_offsets_seconds', 'delta_t_star_seconds'):
        values = config[key]
        if len(values) != 2 or not np.isfinite(values).all() or not values[0] < 0 < values[1]:
            raise ValueError(f'{key} must contain finite bounds bracketing zero')
    for key, minimum in dict(min_common_frequencies=3, samples_per_cycle=4,
                             refine_basins=1, refine_steps=1).items():
        if type(config[key]) is not int or config[key] < minimum:
            raise ValueError(f'{key} must be an integer >= {minimum}')
    tolerance = config['convergence_loss_tolerance']
    if not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError('convergence_loss_tolerance must be finite and positive')
    return config


class Spectrum:
    def __init__(self, frequency, d1, d2):
        self.frequency = frequency
        self.delay_phase = -2 * np.pi * frequency
        self.dispersion_phase = 2 * frequency * np.log(frequency / REFERENCE_HZ)
        self.d1, self.d2 = d1, d2
        self.relative = d1 * np.conj(d2)

    def green(self, delay, dispersion):
        return np.exp(1j * (self.delay_phase * delay + self.dispersion_phase * dispersion))

    def loss(self, delay, dispersion):
        loss = float(np.mean(abs(self.d1 - self.d2 * self.green(delay, dispersion))**2))
        if not 0 <= loss <= 4 + 1e-9:
            raise ValueError(f'Phase-only loss outside [0, 4]: {loss}')
        return min(loss, 4.)

    def grid(self, delays, dispersions):
        # The separable Green function avoids a delay × dispersion × frequency allocation.
        a = np.exp(1j * delays[:, None] * self.delay_phase)
        b = np.exp(1j * dispersions[:, None] * self.dispersion_phase)
        b *= np.conj(self.relative) / len(self.frequency)
        base = np.mean(abs(self.d1)**2 + abs(self.d2)**2)
        return np.clip(base - 2 * np.einsum('if,jf->ij', a, b).real, 0, 4)


def grid_minima(surface, count):
    padded = np.pad(surface, 1, constant_values=np.inf)
    rows, cols = surface.shape
    local = np.ones_like(surface, dtype=bool)
    for i, j in product(range(3), repeat=2):
        if (i, j) != (1, 1):
            local &= surface <= padded[i:i + rows, j:j + cols]
    indices = np.flatnonzero(local)
    order = np.argsort(surface.flat[indices], kind='stable')[:count]
    return np.column_stack(np.unravel_index(indices[order], surface.shape))


def fit(spectrum, bounds, initial, config):
    names = ('delay', 'dispersion')[:len(bounds)]
    phases = (spectrum.delay_phase, spectrum.dispersion_phase)
    limits = np.asarray(bounds)
    cycles = np.ptp(limits, axis=1) * np.array([max(abs(p)) for p in phases[:len(bounds)]]) / (2 * np.pi)
    intervals = np.maximum(2, np.ceil(config['samples_per_cycle'] * cycles)).astype(int)
    # Rotate and scale local steps to follow the delay/dispersion trade-off.
    # In a narrow band the same phase change can require very different steps
    # along and across the valley, so keep the axis steps for bound refinement.
    design = np.column_stack(phases[:len(bounds)]) * (np.ptp(limits, axis=1) / intervals)
    _, singular, directions = np.linalg.svd(design, full_matrices=False)
    directions *= np.minimum(singular[0] / singular, 32.)[:, None]
    local_offsets = np.vstack((np.eye(len(bounds)), directions))
    study = optuna.create_study(direction='minimize', sampler=optuna.samplers.RandomSampler(seed=0))

    def objective(trial):
        values = [trial.suggest_float(name, *limit) for name, limit in zip(names, bounds)]
        return spectrum.loss(*values, *([0.] if len(bounds) == 1 else []))

    seen = {}

    def evaluate(points):
        values = []
        for point in points:
            key = tuple(map(float, point))
            if key in seen:
                values.append(seen[key])
                continue
            params = dict(zip(names, key))
            study.enqueue_trial(params)
            trial = study.ask()
            value = objective(trial)
            study.tell(trial, value)
            seen[key] = value
            values.append(value)
        return np.asarray(values)

    evaluate([initial])
    pass_losses = []
    for factor in (1, 2):
        axes = [np.linspace(*limit, n * factor + 1) for limit, n in zip(bounds, intervals)]
        surface = spectrum.grid(axes[0], axes[1] if len(bounds) == 2 else np.zeros(1))
        minima = grid_minima(surface, config['refine_basins'])
        centers = [np.array([axis[i] for axis, i in zip(axes, index)]) for index in minima]
        steps = np.ptp(limits, axis=1) / (factor * intervals)
        # Refine multiple distinct coarse-grid minima through queued Optuna trials.
        for center in centers:
            score = evaluate([center])[0]
            step = steps.copy()
            for _ in range(config['refine_steps']):
                offsets = local_offsets * step
                for _ in range(4):
                    points = np.clip(np.vstack((center + offsets, center - offsets)), *limits.T)
                    scores = evaluate(points)
                    index = int(np.argmin(scores))
                    if scores[index] >= score:
                        break
                    center, score = points[index], scores[index]
                step *= .5
        pass_losses.append(study.best_value)
    improvement = pass_losses[0] - pass_losses[1]
    return (study.best_params, float(study.best_value), float(improvement),
            improvement <= config['convergence_loss_tolerance'], len(study.trials))


def evaluate_band(spectrum, original, config):
    delay_bounds = tuple(original + offset for offset in config['delay_offsets_seconds'])
    star_bounds = tuple(config['delta_t_star_seconds'])
    original_loss = spectrum.loss(original, 0.)
    delay, loss_b, gap_b, converged_b, trials_b = fit(spectrum, [delay_bounds], [original], config)
    dispersion, loss_c, gap_c, converged_c, trials_c = fit(
        spectrum, [delay_bounds, star_bounds], [delay['delay'], 0.], config)
    row = dict(original_delay=original, delay_only_delay=delay['delay'],
               dispersion_delay=dispersion['delay'], delta_t_star=dispersion['dispersion'],
               original_loss=original_loss, delay_loss=loss_b, dispersion_loss=loss_c,
               delay_grid_improvement=gap_b, dispersion_grid_improvement=gap_c,
               delay_converged=converged_b, dispersion_converged=converged_c,
               delay_trials=trials_b, dispersion_trials=trials_c)
    for label, before, after in (('delay', original_loss, loss_b),
                                 ('dispersion', loss_b, loss_c), ('total', original_loss, loss_c)):
        row[f'{label}_absolute_reduction'] = before - after
        row[f'{label}_percent_reduction'] = 100 * (before - after) / before if before > 1e-12 else None
    return row


def included_record(group, name):
    lines = group[f'{name}.json'].asstr()[()]
    return json.loads(lines if isinstance(lines, str) else '\n'.join(lines))['data']['included']

def utc_ns(value):
    return int(np.datetime64(value.removesuffix('Z'), 'ns').astype('int64'))


def pair_inputs(tensor, boundaries, fft, event, stations):
    metadata = boundaries[f'collections/boundaries/events/included/{event}']
    origin = utc_ns(included_record(metadata, 'event')['time'])
    arrivals = []
    for station in stations:
        pick = included_record(metadata, station)['station_p_arrival']
        arrival = utc_ns(pick['time'])
        if pick['reliable'] is not True or arrival <= origin:
            raise ValueError(f'{event}/{station}: invalid recorded P arrival')
        reference = fft(event, station)
        if reference != origin:
            raise ValueError(f'{event}/{station}: FFT origin disagrees with event origin')
        arrivals.append(arrival)
    frequency = tensor['common_accepted_freqs_of_pair'][:].astype(float)
    phases = [tensor[key][:].astype(complex) for key in ('D_phase1', 'D_phase2')]
    if (frequency.ndim != 1 or not np.isfinite(frequency).all() or
            (frequency <= 0).any() or (np.diff(frequency) <= 0).any() or
            any(p.shape != frequency.shape or not np.allclose(abs(p), 1., atol=1e-10, rtol=0)
                for p in phases)):
        raise ValueError(f'{tensor.name}: invalid accepted frequencies or phase-only spectra')
    return frequency, *phases, (arrivals[0] - arrivals[1]) / 1e9, origin


def fft_reader(archive):
    @lru_cache(maxsize=None)
    def reference(event, station):
        paths = []
        prefix = f'{event}_{station}_'
        for root in archive['files'].values():
            group = root.get(f'{event}/waveform_pipeline')
            if group is not None:
                paths.extend(group[name] for name in group if name.startswith(prefix)
                             and name.endswith('_FFT.npz'))
        if len(paths) != 1:
            raise ValueError(f'{event}/{station}: ambiguous or missing FFT metadata')
        attrs = paths[0].attrs
        prefix = 'HHL_' if attrs.get('waveform_layout') == 'lqt_fft_v1' else ''
        if attrs.get(f'{prefix}time_reference_kind') != 'event_origin':
            raise ValueError(f'{event}/{station}: expected event-origin HHL FFT')
        return int(attrs[f'{prefix}time_reference_ns'])
    return reference


def select_pairs(archive, event, stations, all_pilot):
    pilot = sorted(archive['pilot_training_set'])
    if archive.attrs.get('format') != 'earthgreen_phase_only_inputs_v1':
        raise ValueError('Expected the published phase-only tensor archive')
    if not pilot or not set(pilot) <= set(archive['training_set']):
        raise ValueError('Expected a nonempty published pilot subset of training')
    if event and event not in pilot:
        raise ValueError('Requested event is absent from the published pilot set')
    for name in [event] if event else pilot:
        pairs = archive[f'events/{name}/station_pairs']
        for label in sorted(pairs):
            pair = tuple(label.split('__'))
            if stations and set(pair) != set(stations):
                continue
            yield name, pair, pairs[label]
            if not all_pilot:
                return


def summarize(rows):
    summaries = []
    for low, high in BANDS:
        band = f'{low:g}–{high:g}'
        group = [r for r in rows if r['band'] == band]
        valid = [r for r in group if r['status'] in ('ok', 'convergence_unconfirmed')]
        item = dict(band=band, pairs=len(valid), insufficient=len(group) - len(valid),
                    convergence_unconfirmed=sum(r['status'] == 'convergence_unconfirmed' for r in valid))
        for key in EXPERIMENTS:
            values = [r[f'{key}_loss'] for r in valid]
            counts, edges = np.histogram(values, bins=np.linspace(0, 4, 41))
            item[key] = dict(mean=float(np.mean(values)) if values else None,
                             median=float(np.median(values)) if values else None,
                             histogram_counts=counts.tolist(), histogram_edges=edges.tolist())
        reductions = [r['dispersion_absolute_reduction'] for r in valid]
        item['mean_dispersion_reduction'] = float(np.mean(reductions)) if reductions else None
        item['median_dispersion_reduction'] = float(np.median(reductions)) if reductions else None
        summaries.append(item)
    return summaries


def figures(output, summary, rows, examples, config):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    fig, axes = plt.subplots(2, 4, figsize=(15, 7), layout='constrained')
    for ax, item in zip(axes.flat, summary):
        for key, label in EXPERIMENTS.items():
            histogram = item[key]
            ax.stairs(histogram['histogram_counts'], histogram['histogram_edges'], label=label)
        ax.set(title=f"{item['band']} Hz (n={item['pairs']})", xlabel='Cross-loss', ylabel='Pair count')
    axes.flat[-1].axis('off')
    axes.flat[0].legend(fontsize=8)
    fig.savefig(output / 'cross_loss_distributions.png', dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 4), layout='constrained')
    for key, label in EXPERIMENTS.items():
        ax.plot([item['band'] for item in summary],
                [item[key]['mean'] if item[key]['mean'] is not None else np.nan for item in summary],
                'o-', label=label)
    ax.set(xlabel='Frequency band (Hz)', ylabel='Mean pair cross-loss', ylim=(0, 4))
    ax.legend()
    fig.savefig(output / 'cross_loss_by_band.png', dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(2, len(BANDS), figsize=(20, 6), layout='constrained')
    for column, item in enumerate(summary):
        group = [r for r in rows if r['band'] == item['band'] and 'delta_t_star' in r]
        delay, star = axes[:, column]
        for key, label in [('delay_only_delay', 'Delay only'), ('dispersion_delay', 'With dispersion')]:
            delay.hist([r[key] for r in group], bins=20, histtype='step', label=label)
        star.hist([r['delta_t_star'] for r in group], bins=np.linspace(*config['delta_t_star_seconds'], 21))
        delay.set(title=f"{item['band']} Hz", xlabel='Best Δτ₀ (s)')
        star.set(xlabel='Best Δt* (s)')
    axes[0, 0].set_ylabel('Pair count')
    axes[1, 0].set_ylabel('Pair count')
    axes[0, 0].legend(fontsize=8)
    fig.savefig(output / 'parameter_distributions.png', dpi=160)
    plt.close(fig)

    if not examples:
        return
    with PdfPages(output / 'pair_heatmaps_and_phase.pdf') as pdf:
        for row, spectrum in examples.values():
            original = row['original_delay']
            delay_bounds = [original + offset for offset in config['delay_offsets_seconds']]
            delays = np.linspace(*delay_bounds, 401)
            stars = np.linspace(*config['delta_t_star_seconds'], 301)
            fig, (heat, phase) = plt.subplots(1, 2, figsize=(13, 5), layout='constrained')
            image = heat.pcolormesh(delays, stars, spectrum.grid(delays, stars).T,
                                    shading='auto', vmin=0, vmax=4, rasterized=True)
            fig.colorbar(image, ax=heat, label='Cross-loss')
            heat.set(xlabel='Δτ₀ (s)', ylabel='Δt* (s)')
            phase.scatter(spectrum.frequency, np.angle(spectrum.relative), s=19, c='black', label='Observed')
            fits = [(original, 0.), (row['delay_only_delay'], 0.),
                    (row['dispersion_delay'], row['delta_t_star'])]
            for label, (delay, star) in zip(EXPERIMENTS.values(), fits):
                heat.scatter(delay, star, marker='x', label=label)
                phase.scatter(spectrum.frequency, np.angle(spectrum.green(delay, star)), s=9, label=label)
            heat.legend(fontsize=8)
            phase.set(xlabel='Frequency (Hz)', ylabel='Wrapped phase difference (rad)')
            phase.legend(fontsize=8)
            fig.suptitle(f"{row['event']} | {row['station1']} / {row['station2']} | {row['band']} Hz")
            pdf.savefig(fig)
            plt.close(fig)


def self_test():
    f = np.linspace(.5, 30., 119)
    delay, star = -.173, .137
    d2 = np.exp(1j * np.sqrt(f))
    d1 = d2 * np.exp(-2j * np.pi * f * (delay - star / np.pi * np.log(f / 4)))
    spectrum = Spectrum(f, d1, d2)
    if not np.allclose(spectrum.green(delay, 0.), np.exp(-2j * np.pi * f * delay)):
        raise RuntimeError('Zero dispersion does not reproduce pure delay')
    if Spectrum(f, -d2, d2).loss(0., 0.) < 4 - 1e-12 or spectrum.loss(delay, star) > 1e-25:
        raise RuntimeError('Cross-loss endpoint check failed')
    result = evaluate_band(spectrum, 0., DEFAULTS)
    if (result['dispersion_loss'] > 1e-8 or not result['dispersion_converged'] or
            abs(result['dispersion_delay'] - delay) > 1e-5 or abs(result['delta_t_star'] - star) > 1e-5):
        raise RuntimeError(f'Synthetic recovery failed: {result}')
    return result


def write_excel_csv(path, fields, rows):
    # A BOM keeps Greek-locale Excel from misreading the en dash in band labels.
    with path.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, delimiter=';')
        writer.writeheader()
        for row in rows:
            writer.writerow({
                key: (str(value).replace('.', ',') if isinstance(value, float) else value)
                for key, value in row.items()
            })


def write_excel_workbook(path, fields, rows):
    from openpyxl import Workbook

    workbook = Workbook()
    sheet = workbook.active
    sheet.title = 'Pair results'
    sheet.append(fields)
    for row in rows:
        # Excel stores only 15 significant digits in numeric cells.
        sheet.append([str(row[field]) if field == 'origin_ns' else row.get(field)
                      for field in fields])
    sheet.freeze_panes = 'A2'
    sheet.auto_filter.ref = sheet.dimensions
    for column, field in zip(sheet.columns, fields):
        sheet.column_dimensions[column[0].column_letter].width = max(
            len(field) + 2, 58 if field == 'event' else 17)
        if field.endswith('_loss') or field.endswith('_reduction'):
            for cell in column[1:]:
                cell.number_format = '0.000000'
    workbook.save(path)


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('preprocessing', nargs='?', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--config', type=Path, default=Path(__file__).resolve().parents[1] / 'configuration.yaml')
    parser.add_argument('--event')
    parser.add_argument('--stations', nargs=2)
    parser.add_argument('--all-pilot', action='store_true')
    parser.add_argument('--self-test', action='store_true')
    args = parser.parse_args()
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    if args.self_test:
        print(json.dumps(self_test(), indent=2))
        return
    if args.preprocessing is None or args.output is None:
        parser.error('preprocessing and --output are required for an archive run')
    if args.all_pilot and (args.event or args.stations):
        parser.error('--all-pilot cannot be combined with --event or --stations')
    if args.stations and args.stations[0] == args.stations[1]:
        parser.error('--stations requires two distinct station IDs')
    if args.output.exists():
        parser.error('--output must be a new directory')
    config = settings(args.config)
    paths = [args.preprocessing.resolve() / f'{name}.hd5'
             for name in ('tensor_data', 'boundaries', 'fourier_signals')]
    hashes = {str(path): sha256(path) for path in paths}
    rows, examples = [], {}
    with h5py.File(paths[0], 'r') as tensor, h5py.File(paths[1], 'r') as boundaries, h5py.File(paths[2], 'r') as fourier:
        fft = fft_reader(fourier)
        for event, stations, pair in select_pairs(tensor, args.event, args.stations, args.all_pilot):
            f, d1, d2, original, origin = pair_inputs(pair, boundaries, fft, event, stations)
            for low, high in BANDS:
                band = f'{low:g}–{high:g}'
                mask = (f >= low - 1e-12) & (f <= high + 1e-12)
                row = dict(event=event, station1=stations[0], station2=stations[1], band=band,
                           band_low_hz=low, band_high_hz=high, frequencies=int(mask.sum()),
                           origin_ns=origin, original_delay=original, status='insufficient_frequencies')
                if row['frequencies'] >= config['min_common_frequencies']:
                    spectrum = Spectrum(f[mask], d1[mask], d2[mask])
                    row.update(evaluate_band(spectrum, original, config))
                    row['status'] = ('ok' if row['delay_converged'] and row['dispersion_converged']
                                     else 'convergence_unconfirmed')
                    if band not in examples or (examples[band][0]['status'] != 'ok' and row['status'] == 'ok'):
                        examples[band] = (row, spectrum)
                rows.append(row)
            if args.all_pilot and len(rows) % (25 * len(BANDS)) == 0:
                print(f'Processed {len(rows) // len(BANDS)} pilot pairs', flush=True)
    if not rows:
        parser.error('No saved pilot pair matches the selection')
    if hashes != {str(path): sha256(path) for path in paths}:
        raise RuntimeError('Preprocessing archive changed during the diagnostic')
    result = summarize(rows)
    args.output.mkdir(parents=True, exist_ok=False)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with (args.output / 'pair_results.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    write_excel_csv(args.output / 'pair_results_excel_el.csv', fields, rows)
    write_excel_workbook(args.output / 'pair_results.xlsx', fields, rows)
    (args.output / 'summary.json').write_text(json.dumps(dict(
        reference_frequency_hz=REFERENCE_HZ, config=config, inputs_sha256=hashes, inputs_unchanged=True,
        band_edges='inclusive', aggregation='equal weight per pair; insufficient bands excluded',
        convergence='Loss improvement upon doubling scan resolution and refining basins; empirical check',
        percent_reduction='Relative to the preceding comparison loss; blank if baseline <= 1e-12',
        examples=[dict(event=row['event'], station1=row['station1'], station2=row['station2'], band=band)
                  for band, (row, _) in examples.items()],
        bands=result), ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    figures(args.output, result, rows, examples, config)
    print(f'Wrote {len(rows)} pair-band results to {args.output}')


if __name__ == '__main__':
    main()
