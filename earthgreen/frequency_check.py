"""Independent frequency diagnostics using previously certified pair-delay scans."""
import argparse
import csv
import json
from pathlib import Path
import time

import h5py
import numpy as np

from .delay_scan import DelaySpectrum
from .diagnose_gradients import sha256, table

BANDS=((.5,2.),(2.,5.),(5.,10.),(10.,20.),(20.,30.))


def band_mask(f,low,high,first=False):
    return ((f>=low-1e-12) if first else (f>low+1e-12))&(f<=high+1e-12)


def residuals(f,d1,d2,delay,polarity=1):
    return np.abs(d1-polarity*d2*np.exp(-2j*np.pi*f*delay))**2


def fixed_delay_losses(f,d1,d2,reference,same,opposite):
    same_loss=residuals(f,d1,d2,same)
    opposite_loss=residuals(f,d1,d2,opposite,-1)
    sign=1 if same_loss.mean()<=opposite_loss.mean() else -1
    return dict(reference=residuals(f,d1,d2,reference),reference_flipped=residuals(f,d1,d2,reference,-1),
        broadband_same=same_loss,broadband_opposite=opposite_loss,
        broadband_either=same_loss if sign==1 else opposite_loss),sign


def write_csv(path,rows):
    with path.open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def frequency_profiles(arrays):
    f=arrays['frequency_hz'];edges=np.arange(.5,30.00001,.5)
    indices=np.searchsorted(edges[1:],np.round(f,12),side='left')
    if (indices>=len(edges)-1).any():raise ValueError('Frequency outside diagnostic range')
    result=[]
    for split,mask in (('training',arrays['split']==0),('validation',arrays['split']==1),('combined',np.ones(len(f),bool))):
        counts=np.bincount(indices[mask],minlength=len(edges)-1)
        totals={key:np.bincount(indices[mask],weights=arrays[key][mask],minlength=len(edges)-1)
                for key in ('reference','reference_flipped','broadband_same','broadband_opposite','broadband_either')}
        for i,count in enumerate(counts):
            if count:
                result.append(dict(split=split,low_hz=float(edges[i]),high_hz=float(edges[i+1]),observations=int(count),
                    **{key:float(value[i]/count) for key,value in totals.items()}))
    return result


def exact_frequency_rows(arrays):
    """Group the stored frequencies to 12 decimal places, without resampling spectra."""
    rows=[]
    for split,mask in (('training',arrays['split']==0),('validation',arrays['split']==1),
                       ('combined',np.ones(len(arrays['split']),bool))):
        frequencies,inverse=np.unique(np.round(arrays['frequency_hz'][mask],12),return_inverse=True)
        counts=np.bincount(inverse,minlength=len(frequencies))
        totals={key:np.bincount(inverse,weights=arrays[key][mask],minlength=len(frequencies))
                for key in ('reference','reference_flipped','broadband_same','broadband_opposite','broadband_either')}
        for i,frequency in enumerate(frequencies):
            rows.append(dict(split=split,frequency_hz=float(frequency),observations=int(counts[i]),
                **{key:float(value[i]/counts[i]) for key,value in totals.items()}))
    return rows


def band_summaries(rows):
    summary=[]
    for low,high in BANDS:
        for split in ('training','validation','combined'):
            group=[r for r in rows if r['low_hz']==low and r['high_hz']==high and (split=='combined' or r['split']==split)]
            count=sum(r['frequencies'] for r in group)
            if count:
                summary.append(dict(split=split,low_hz=low,high_hz=high,pairs=len(group),observations=count,
                    one_frequency_pairs=sum(r['frequencies']==1 for r in group),
                    two_frequency_pairs=sum(r['frequencies']==2 for r in group),
                    **{key:sum(r['frequencies']*r[key] for r in group)/count for key in
                       ('reference','broadband_same','broadband_either','band_same','band_opposite','band_either','band_either_lower')}))
    return summary


def plots(output,profiles,bands,arrays):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,1,figsize=(12,9),layout='constrained')
    group=[r for r in profiles if r['split']=='combined']
    x=[(r['low_hz']+r['high_hz'])/2 for r in group]
    for key,label in (('reference','Reference delay'),('broadband_same','One broadband delay, same polarity'),
                      ('broadband_either','One broadband delay and one sign per pair')):
        axes[0].plot(x,[r[key] for r in group],label=label)
    axes[0].set(xlabel='Frequency (Hz), 0.5-Hz bins',ylabel='Observation-weighted cross loss',ylim=(0,4))
    axes[0].legend();axes[0].grid(alpha=.2)
    group=[r for r in bands if r['split']=='combined'];x=np.arange(len(group))
    for offset,key,label in ((-.25,'broadband_same','Fixed broadband delay'),(0,'band_same','Independent band delay'),
                             (.25,'band_either','Independent band delay + sign')):
        axes[1].bar(x+offset,[r[key] for r in group],width=.25,label=label)
    axes[1].set_xticks(x,[f"{r['low_hz']:g}-{r['high_hz']:g}" for r in group])
    axes[1].set(xlabel='Disjoint frequency band (Hz)',ylabel='Observation-weighted cross loss')
    axes[1].legend();axes[1].grid(axis='y',alpha=.2)
    fig.savefig(output/'loss_by_frequency.png',dpi=180);fig.savefig(output/'loss_by_frequency.pdf');plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(13,4),layout='constrained')
    for ax,key,title in ((axes[0],'broadband_same','One broadband delay'),(axes[1],'broadband_either','One broadband delay + sign')):
        ax.hist2d(arrays['frequency_hz'],arrays[key],bins=(59,50),range=((.5,30),(0,4)),cmap='viridis')
        ax.set(title=title,xlabel='Frequency (Hz)',ylabel='Per-observation cross loss')
    fig.savefig(output/'frequency_residual_distribution.png',dpi=180);plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source_scan',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();source=args.source_scan.resolve();output=args.output.resolve()
    previous=json.loads((source/'results.json').read_text())
    input_file=next(Path(p) for p in previous['provenance'] if Path(p).name=='tensor_data.hd5')
    if sha256(input_file)!=previous['provenance'][str(input_file)]:raise ValueError('Input changed since the pair scan')
    protected={str(p):sha256(p) for p in (input_file,source/'pair_results.csv',source/'results.json')}
    with (source/'pair_results.csv').open() as stream:
        old=list(csv.DictReader(stream))
    wide={(int(r['pair_index']),float(r['band_high'])):r for r in old if r['range']=='wide'}
    full=sorted([r for r in old if r['range']=='wide' and float(r['band_high'])==30.],key=lambda r:int(r['pair_index']))
    output.mkdir(parents=True,exist_ok=False)
    rows=[];pieces={key:[] for key in ('frequency_hz','pair_index','split','reference','reference_flipped','broadband_same','broadband_opposite','broadband_either')}
    started=time.monotonic();max_gap=0.
    with h5py.File(input_file,'r') as archive:
        for row in full:
            event,first,second=row['event'],row['station1'],row['station2'];index=int(row['pair_index'])
            pair=archive[f'events/{event}/station_pairs/{first}__{second}']
            f=pair['common_accepted_freqs_of_pair'][:];d1=pair['D_phase1'][:];d2=pair['D_phase2'][:]
            keep=(f>=.5-1e-12)&(f<=30+1e-12);f,d1,d2=f[keep],d1[keep],d2[keep]
            losses,sign=fixed_delay_losses(f,d1,d2,float(row['reference_delay']),float(row['same_delay']),float(row['opposite_delay']))
            for key,expected in (('broadband_same','same_loss'),('broadband_opposite','opposite_loss'),('broadband_either','either_loss')):
                np.testing.assert_allclose(losses[key].mean(),float(row[expected]),rtol=0,atol=1e-12)
            pieces['frequency_hz'].append(f);pieces['pair_index'].append(np.full(len(f),index,dtype=np.int32))
            pieces['split'].append(np.full(len(f),0 if row['split']=='training' else 1,dtype=np.int8))
            for key in losses:pieces[key].append(losses[key])
            covered=np.zeros(len(f),dtype=int)
            for low,high in BANDS:
                mask=band_mask(f,low,high,first=low==.5);covered+=mask
                if not mask.any():continue
                if low==.5 and high==2.:
                    earlier=wide[(index,2.)]
                    a=dict(delay=float(earlier['same_delay']),loss=float(earlier['same_loss']),certified_lower=float(earlier['same_lower']))
                    b=dict(delay=float(earlier['opposite_delay']),loss=float(earlier['opposite_loss']),certified_lower=float(earlier['opposite_lower']))
                else:
                    spectrum=DelaySpectrum(f[mask],d1[mask],d2[mask],1/float(row['alias_period_seconds']))
                    a=spectrum.scan(float(row['lower']),float(row['upper']),float(row['reference_delay']),1)
                    b=spectrum.scan(float(row['lower']),float(row['upper']),float(row['reference_delay']),-1)
                    max_gap=max(max_gap,a['certified_gap'],b['certified_gap'])
                rows.append(dict(pair_index=index,event=event,station1=first,station2=second,split=row['split'],
                    low_hz=low,high_hz=high,frequencies=int(mask.sum()),broadband_sign=sign,
                    reference=float(losses['reference'][mask].mean()),broadband_same=float(losses['broadband_same'][mask].mean()),
                    broadband_either=float(losses['broadband_either'][mask].mean()),
                    band_same_delay=a['delay'],band_same=a['loss'],band_opposite_delay=b['delay'],band_opposite=b['loss'],
                    band_either=min(a['loss'],b['loss']),band_either_lower=min(a['certified_lower'],b['certified_lower'])))
            assert (covered==1).all()
            if (index+1)%200==0:print(json.dumps(dict(pairs=index+1,seconds=time.monotonic()-started)),flush=True)
    arrays={key:np.concatenate(values) for key,values in pieces.items()}
    profiles=frequency_profiles(arrays);bands=band_summaries(rows)
    write_csv(output/'frequency_bins.csv',profiles);write_csv(output/'pair_band_results.csv',rows)
    write_csv(output/'cross_loss_by_exact_frequency.csv',exact_frequency_rows(arrays))
    write_csv(output/'band_summary.csv',bands)
    np.savez_compressed(output/'frequency_losses.npz',**arrays)
    for split,mask in (('training',arrays['split']==0),('validation',arrays['split']==1),('combined',np.ones(len(arrays['split']),bool))):
        expected=next(r for r in previous['summary'] if r['range']=='wide' and r['band']=='0.5-30' and r['split']==split)
        np.testing.assert_allclose(arrays['broadband_same'][mask].mean(),expected['same'],rtol=0,atol=1e-12)
        np.testing.assert_allclose(arrays['broadband_either'][mask].mean(),expected['either'],rtol=0,atol=1e-12)
    plots(output,profiles,bands,arrays)
    assert protected=={name:sha256(Path(name)) for name in protected}
    result=dict(source_scan=str(source),pairs=len(full),observations=len(arrays['frequency_hz']),
        bands=bands,original_delay_experiments=previous['summary'],protected_files=protected,inputs_unchanged=True,
        max_new_band_certificate_gap=max_gap,elapsed_seconds=time.monotonic()-started,
        interpretation='One shared delay and sign per pair across all frequencies for broadband profiles. '
            'Independent band minima allow new delays/signs per band and are a more relaxed diagnostic. '
            'A free delay at a single frequency trivially fits unit-magnitude phases and is not evidence of coherence.')
    (output/'results.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    selected=[r for r in bands if r['split']=='combined']
    text=['# Three independent phase diagnostics',
        'No neural-network training, sigmoid, fitted voxels or Optuna. Training and validation only; test phases are untouched. '
        f'Global delay and polarity scans are reused without alteration from {source}.',
        '## Experiments 1 and 2: optimal shared delay and polarity',
        table(['Band','Split','Initial','Same polarity minimum','Opposite minimum','Best sign per pair'],[
            [r['band'],r['split']]+[f"{r[key]:.9f}" for key in ('initial_cross','same','opposite','either')]
            for r in previous['summary'] if r['range']=='wide']),
        '## Experiment 3: frequency regions',
        'Fixed broadband columns hold one previously optimized 0.5-30 Hz delay and sign per pair across all frequencies. '
        'The independent band columns fit a different delay (and optionally sign) in each disjoint band. '
        'They are more relaxed fits, not losses achievable simultaneously by a single broadband delay.',
        table(['Hz','Observations','Broadband delay: same','Broadband delay: best sign','Independent band delay: same','Independent band delay: best sign','Single-frequency pairs'],[
            [f"{r['low_hz']:g}-{r['high_hz']:g}",r['observations']]+[f"{r[key]:.8f}" for key in
                ('broadband_same','broadband_either','band_same','band_either')]+[r['one_frequency_pairs']] for r in selected]),
        'Every aggregate is weighted by pair-frequency observation count, exactly as the network cross mean. '
        'At a single frequency, an independent delay can always cancel the observed phase modulo a period; '
        'zero loss in that unconstrained problem is tautological. That is why the per-frequency profile holds a common delay. '
        'One sign is chosen per pair, not independently at each frequency.',
        'Validation spectra are fitted here only as an in-sample compatibility diagnostic, not as a generalization test. '
        'Pair minima relax shared-medium and station-cycle consistency constraints. They are optimistic lower bounds, '
        'not necessarily achievable by the neural model.',
        '![Frequency losses](loss_by_frequency.png)','![Per-frequency residual distribution](frequency_residual_distribution.png)']
    (output/'report.md').write_text('\n\n'.join(text)+'\n')
    print('Completed:',output,flush=True)


if __name__=='__main__':main()
