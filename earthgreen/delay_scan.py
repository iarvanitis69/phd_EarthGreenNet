"""Independent scalar delay scan of accepted L-component station-pair spectra."""
import argparse
import csv
from datetime import datetime
import heapq
import json
import math
from pathlib import Path
import time

import h5py
import numpy as np
import torch
import yaml

from .diagnose_gradients import sha256, table
from .model import cross_loss

BANDS = (2.,5.,10.,30.)


def golden_minimum(function, lower, upper):
    ratio=(math.sqrt(5)-1)/2
    c=upper-ratio*(upper-lower);d=lower+ratio*(upper-lower)
    fc,fd=function(c),function(d)
    for _ in range(90):
        if upper-lower<1e-11:break
        if fc<fd:
            upper,d,fd=d,c,fc;c=upper-ratio*(upper-lower);fc=function(c)
        else:
            lower,c,fc=c,d,fd;d=lower+ratio*(upper-lower);fd=function(d)
    candidates=[(function(lower),lower),(function(upper),upper),(fc,c),(fd,d)]
    value,point=min(candidates)
    return point,value


class DelaySpectrum:
    def __init__(self,frequencies,d1,d2,df,oversampling=128):
        self.f=np.asarray(frequencies,dtype=float)
        self.d1,self.d2=np.asarray(d1),np.asarray(d2)
        if (self.f.ndim!=1 or not len(self.f) or self.d1.shape!=self.f.shape or self.d2.shape!=self.f.shape
                or not np.isfinite(self.f).all() or not np.isfinite(self.d1).all() or not np.isfinite(self.d2).all()
                or (self.f<=0).any() or (np.diff(self.f)<=0).any()):raise ValueError('Invalid pair spectra')
        if not np.allclose(np.abs(self.d1),1.,rtol=0,atol=1e-8) or not np.allclose(np.abs(self.d2),1.,rtol=0,atol=1e-8):
            raise ValueError('Spectra must already be normalized')
        indices=np.rint(self.f/df).astype(int)
        if not np.allclose(indices*df,self.f,rtol=0,atol=1e-10):raise ValueError('Frequencies do not match the saved FFT grid')
        divisor=int(np.gcd.reduce(indices))
        self.df=df*divisor;self.k=indices//divisor;self.period=1/self.df
        self.lattice_f=self.k*self.df
        self.q=self.d1*np.conj(self.d2)
        self.base=float(np.mean(np.abs(self.d1)**2+np.abs(self.d2)**2))
        self.curvature=2*float(np.mean(np.abs(self.q)*(2*np.pi*self.lattice_f)**2))
        count=1<<int(math.ceil(math.log2(max(4096,oversampling*int(self.k.max())))))
        coefficients=np.zeros(count,dtype=complex)
        coefficients[self.k]=self.q/len(self.q)
        self.x=np.arange(count+1)*self.period/count
        correlation=np.fft.ifft(coefficients)*count
        self.plus=np.r_[self.base-2*correlation.real,self.base-2*correlation[0].real]
        self.roundoff=1e-11

    def loss(self,delay,polarity=1,lattice=False):
        frequencies=self.lattice_f if lattice else self.f
        return float(np.mean(np.abs(self.d1-polarity*self.d2*np.exp(-2j*np.pi*frequencies*delay))**2))

    def curve(self,delays,polarity=1):
        values=[]
        for start in range(0,len(delays),4096):
            delay=np.asarray(delays[start:start+4096])
            values.extend(np.mean(np.abs(self.d1[None,:]-polarity*self.d2[None,:]*
                np.exp(-2j*np.pi*delay[:,None]*self.f[None,:]))**2,axis=1))
        return np.asarray(values)

    def scan(self,lower,upper,anchor,polarity=1,tolerance=1e-8):
        if not lower<upper:raise ValueError('Delay bounds must be ordered')
        period=self.period
        if upper-lower>=period:
            segments=[(0.,period)]
        else:
            left=lower%period;right=left+upper-lower
            segments=[(left,right)] if right<=period else [(left,period),(0.,right-period)]
        function=lambda t:self.loss(t,polarity,lattice=True)
        grids=[]
        for left,right in segments:
            keep=(self.x>left)&(self.x<right)
            x=np.r_[left,self.x[keep],right]
            y=np.r_[function(left),(self.plus[keep] if polarity==1 else 2*self.base-self.plus[keep]),function(right)]
            grids.append((x,y))
        value,point,grid_number,index=min((float(y[i]),float(x[i]),n,int(i))
            for n,(x,y) in enumerate(grids) for i in [int(np.argmin(y))])
        x,y=grids[grid_number]
        refined,score=golden_minimum(function,x[max(0,index-1)],x[min(len(x)-1,index+1)])
        if score<value:value,point=score,refined
        heap=[];serial=0
        for x,y in grids:
            bounds=np.minimum(y[:-1],y[1:])-self.curvature*np.diff(x)**2/8-self.roundoff
            for i in np.flatnonzero(bounds<value-tolerance):
                heapq.heappush(heap,(float(bounds[i]),serial,float(x[i]),float(x[i+1]),float(y[i]),float(y[i+1])))
                serial+=1
        subdivisions=0
        while heap and value-heap[0][0]>tolerance:
            bound,_,left,right,fl,fr=heapq.heappop(heap)
            middle=(left+right)/2;fm=function(middle)
            if fm<value:value,point=fm,middle
            for a,b,fa,fb in ((left,middle,fl,fm),(middle,right,fm,fr)):
                bound=min(fa,fb)-self.curvature*(b-a)**2/8-self.roundoff
                if bound<value-tolerance:
                    heapq.heappush(heap,(bound,serial,a,b,fa,fb));serial+=1
            subdivisions+=1
            if subdivisions>200000:raise RuntimeError('Global certificate did not converge')
        for left,right in segments:
            if left<=point<=right:
                step=self.period/(len(self.x)-1)
                refined,score=golden_minimum(function,max(left,point-step),min(right,point+step))
                if score<value:value,point=score,refined
                break
        # Curvature bounds certify every discarded interval within tolerance.
        # Account separately for floating differences from the exact FFT lattice.
        frequency_error=4*np.pi*max(abs(lower),abs(upper))*float(np.mean(np.abs(self.q)*np.abs(self.f-self.lattice_f)))
        first=math.ceil((lower-point)/period-1e-12);last=math.floor((upper-point)/period+1e-12)
        if first>last:raise ValueError('Cannot lift periodic minimum to the requested interval')
        multiple=min(last,max(first,round((anchor-point)/period)))
        delay=float(np.clip(point+multiple*period,lower,upper))
        actual=self.loss(delay,polarity)
        certified=max(0.,value-tolerance-frequency_error)
        return dict(delay=delay,loss=actual,certified_lower=certified,
            certified_gap=max(0.,actual-certified),period=period,alias_count=last-first+1,
            dense_grid_points=len(self.x),dense_step=period/(len(self.x)-1),
            subdivisions=subdivisions,lattice_loss_error_bound=frequency_error)


def reference_times(event,stations,velocity):
    edges=np.asarray(velocity['depth_bin_edges_km']);vp=np.asarray(velocity['Vp'])
    result={}
    for name in stations:
        station=event[name]
        # Approved exception: geometry is used only to export a fixed reference time.
        # No voxel IDs, parameters, sigmoid or network are loaded or fitted.
        depth=station['voxel_depth_km'][:];length=station['Lk'][:]
        indices=np.minimum(np.searchsorted(edges[1:],depth,side='right'),len(vp)-1)
        if (depth<edges[0]).any() or (depth>edges[-1]).any():raise ValueError('Reference model depth coverage mismatch')
        result[name]=float(np.sum(length/vp[indices]))
    return result


def fft_metadata(archive,roots,event,station):
    matches=[f'files/{root}/{event}/{station}/{station}_FNN.npz' for root in roots]
    matches=[path for path in matches if path in archive]
    if len(matches)!=1:raise ValueError('Ambiguous or missing saved FFT metadata')
    attrs=archive[matches[0]].attrs
    if str(attrs['phase_component']) not in ('L','HHL'):raise ValueError('Input spectra are not the L component')
    return dict(df=float(attrs['sampling_rate'])/int(attrs['fft_n_samples']),
        time_reference_ns=int(attrs['time_reference_ns']),phase_component=str(attrs['phase_component']),path=matches[0])


def verify_cross(spectrum,delay,polarity):
    with torch.no_grad():
        f=torch.from_numpy(spectrum.f)
        actual=float(cross_loss(torch.from_numpy(spectrum.d1),polarity*torch.from_numpy(spectrum.d2),
            torch.exp(-2j*torch.pi*f*delay),torch.ones(len(f),dtype=torch.complex128)))
    difference=abs(actual-spectrum.loss(delay,polarity))
    if difference>1e-11:raise ValueError('Scalar loss disagrees with production cross_loss')
    return difference


def summarize(rows):
    summary=[]
    for band in BANDS:
        for scope in ('training','validation','combined'):
            for span in ('physical','wide'):
                group=[r for r in rows if r['band_high']==band and r['range']==span and (scope=='combined' or r['split']==scope)]
                n=sum(r['frequencies'] for r in group)
                if not n:continue
                item=dict(band=f'0.5-{band:g}',split=scope,range=span,pairs=len(group),observations=n,
                    initial_cross=sum(r['frequencies']*r['initial_cross'] for r in group)/n)
                for name,column in (('same','same_loss'),('opposite','opposite_loss'),('either','either_loss'),
                                    ('same_certified','same_lower'),('opposite_certified','opposite_lower'),('either_certified','either_lower')):
                    item[name]=sum(r['frequencies']*r[column] for r in group)/n
                item['polarity_flip_improves_pairs']=sum(r['opposite_loss']<r['same_loss']-1e-8 for r in group)
                summary.append(item)
    return summary


def figures(output,rows,pair_data):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    fig,axes=plt.subplots(2,4,figsize=(17,8),layout='constrained')
    for row,span in enumerate(('physical','wide')):
        for col,band in enumerate(BANDS):
            group=[r for r in rows if r['range']==span and r['band_high']==band]
            ax=axes[row,col]
            for key,label in (('same_loss','Same polarity'),('opposite_loss','Opposite polarity'),('either_loss','Either polarity')):
                ax.hist([r[key] for r in group],bins=np.linspace(0,4,51),histtype='step',label=label)
            ax.set(title=f'{span}, 0.5-{band:g} Hz',xlabel='Minimum mean pair cross loss',ylabel='Station pairs')
            ax.legend(fontsize=8);ax.grid(alpha=.2)
    fig.savefig(output/'minimum_loss_histograms.png',dpi=180);plt.close(fig)
    representatives=[]
    for band in BANDS:
        group=sorted([r for r in rows if r['range']=='physical' and r['band_high']==band],key=lambda r:r['either_loss'])
        for r in (group[0],group[len(group)//2],group[-1],max(group,key=lambda r:r['same_loss']-r['opposite_loss'])):
            if (r['pair_index'],band) not in representatives:representatives.append((r['pair_index'],band))
    with PdfPages(output/'loss_vs_delay_examples.pdf') as pdf:
        for page,(index,band) in enumerate(representatives):
            data=pair_data[index];keep=(data['frequencies']>=.5-1e-12)&(data['frequencies']<=band+1e-12)
            spectrum=DelaySpectrum(data['frequencies'][keep],data['d1'][keep],data['d2'][keep],data['df'])
            results=[next(r for r in rows if r['pair_index']==index and r['band_high']==band and r['range']==span) for span in ('physical','wide')]
            fig,axes=plt.subplots(2,2,figsize=(14,9),layout='constrained')
            for ax,r in zip(axes.flat[:2],results):
                count=min(100000,max(4096,int((r['upper']-r['lower'])*band*32)))
                delay=np.linspace(r['lower'],r['upper'],count)
                for polarity,label in ((1,'Same'),(-1,'Opposite')):ax.plot(delay,spectrum.curve(delay,polarity),lw=.6,label=label)
                ax.axvline(r['reference_delay'],color='black',ls='--',label='Reference')
                ax.scatter([r['same_delay'],r['opposite_delay']],[r['same_loss'],r['opposite_loss']],color=['C0','C1'],zorder=4)
                ax.set(title=r['range']+' range',xlabel='Delta T = T1 - T2 (seconds)',ylabel='Mean cross loss');ax.legend()
            ax=axes[1,0];ax.plot(spectrum.x,spectrum.plus,label='Same');ax.plot(spectrum.x,2*spectrum.base-spectrum.plus,label='Opposite')
            ax.set(title=f'One FFT alias period: {spectrum.period:.6g} s',xlabel='Delta T modulo period (s)',ylabel='Mean cross loss');ax.legend()
            ax=axes[1,1];r=results[0];ax.scatter(spectrum.f,np.angle(spectrum.q),label='Observed phase difference')
            for polarity,label,key in ((1,'Same fit','same_delay'),(-1,'Opposite fit','opposite_delay')):
                angle=np.angle(polarity*np.exp(-2j*np.pi*spectrum.f*r[key]));ax.scatter(spectrum.f,angle,s=12,label=label)
            ax.set(xlabel='Frequency (Hz)',ylabel='Wrapped phase (radians)');ax.legend()
            for ax in axes.flat:ax.grid(alpha=.2)
            fig.suptitle(f"{data['event']} | {data['station1']} / {data['station2']} | 0.5-{band:g} Hz")
            pdf.savefig(fig)
            if page==0:fig.savefig(output/'loss_vs_delay_example.png',dpi=160)
            plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('preprocessing',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--tolerance',type=float,default=1e-8)
    args=parser.parse_args();base=args.preprocessing.resolve();output=args.output.resolve()
    if not np.isfinite(args.tolerance) or args.tolerance<1e-10:parser.error('tolerance must be finite and at least 1e-10')
    files=[base/'tensor_data.hd5',base/'tensor_data_state.hd5',base/'config.yaml']
    hashes={str(p):sha256(p) for p in files}
    config=yaml.safe_load(files[2].read_text());selection=config['velocity_model'];velocity=config[selection] if isinstance(selection,str) else selection
    output.mkdir(parents=True,exist_ok=False)
    rows=[];pair_data=[];phases={};max_error=0.;started=time.monotonic()
    with h5py.File(files[0],'r') as source,h5py.File(files[1],'r') as state:
        roots=list(state['files'])
        splits={key:sorted(source[key+'_set']) for key in ('training','validation')}
        if set(splits['training'])&set(splits['validation']):raise ValueError('Overlapping splits')
        for split,names in splits.items():
            for name in names:
                event=source['events'][name]
                stations=[k for k in event if k!='station_pairs']
                times=reference_times(event,stations,velocity)
                metadata={station:fft_metadata(state,roots,name,station) for station in stations}
                for label,pair in event['station_pairs'].items():
                    first,second=label.split('__');a,b=metadata[first],metadata[second]
                    if a['df']!=b['df'] or a['time_reference_ns']!=b['time_reference_ns']:raise ValueError('Pair FFT references disagree')
                    f=pair['common_accepted_freqs_of_pair'][:];d1=pair['D_phase1'][:];d2=pair['D_phase2'][:]
                    index=len(pair_data)
                    pair_data.append(dict(event=name,station1=first,station2=second,frequencies=f,d1=d1,d2=d2,df=a['df']))
                    phases[f'p{index:05d}_frequency_hz']=f;phases[f'p{index:05d}_observed_phase_rad']=np.angle(d1*np.conj(d2))
                    reference=times[first]-times[second];radius=.2*(times[first]+times[second])
                    for band in BANDS:
                        keep=(f>=.5-1e-12)&(f<=band+1e-12)
                        if not keep.any():continue
                        spectrum=DelaySpectrum(f[keep],d1[keep],d2[keep],a['df'])
                        for span,r in (('physical',radius),('wide',max(20.,10*radius))):
                            lower,upper=reference-r,reference+r
                            minima={}
                            for polarity in (1,-1):
                                answer=spectrum.scan(lower,upper,reference,polarity,args.tolerance)
                                minima[polarity]=answer
                                max_error=max(max_error,verify_cross(spectrum,answer['delay'],polarity))
                            max_error=max(max_error,verify_cross(spectrum,reference,1))
                            same,opposite=minima[1],minima[-1]
                            rows.append(dict(pair_index=index,event=name,split=split,station1=first,station2=second,
                                band_low=.5,band_high=band,frequencies=int(keep.sum()),range=span,lower=lower,upper=upper,
                                reference_delay=reference,reference_time1=times[first],reference_time2=times[second],
                                initial_cross=spectrum.loss(reference),same_delay=same['delay'],same_loss=same['loss'],
                                opposite_delay=opposite['delay'],opposite_loss=opposite['loss'],
                                either_loss=min(same['loss'],opposite['loss']),same_lower=same['certified_lower'],
                                opposite_lower=opposite['certified_lower'],either_lower=min(same['certified_lower'],opposite['certified_lower']),
                                max_certified_gap=max(same['certified_gap'],opposite['certified_gap']),alias_period_seconds=spectrum.period,
                                same_alias_count=same['alias_count'],opposite_alias_count=opposite['alias_count'],
                                dense_grid_points=same['dense_grid_points'],dense_step=same['dense_step']))
                    if len(pair_data)%100==0:print(json.dumps(dict(pairs=len(pair_data),rows=len(rows),seconds=time.monotonic()-started)),flush=True)
    summary=summarize(rows)
    with (output/'pair_results.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    np.savez_compressed(output/'observed_phases.npz',**phases)
    results=dict(pairs=len(pair_data),rows=len(rows),bands=BANDS,summary=summary,
        max_cross_loss_verification_error=max_error,max_global_certificate_gap=max(r['max_certified_gap'] for r in rows),
        provenance=hashes,reference='Fixed sum(Lk/Vp(depth)) only; no voxel parameters are fitted or read beyond reference export.',
        sign='Delta T = T1 - T2; phase difference angle(D1*conj(D2)); residual D1 - p*D2*exp(-i2pi*f*Delta T).',
        physical_range='Delta T_ref +/- 0.2*(Tref1+Tref2); includes all delays allowed by the original +/-20% slowness bounds.',
        wide_range='Delta T_ref +/- max(20 seconds,10*physical half-width).',
        certificate='Dense FFT-lattice scan; golden local refinement; curvature-bounded interval subdivision. '
            'Certified lower values include floating FFT-lattice mismatch. Minima are numerical to the reported certificate gap.',
        lower_bound='Observation-count weighted independent pair minima. Shared-station cycle consistency and shared-structure constraints are relaxed. '
            'Either-polarity additionally permits an independent sign per pair; it need not correspond to consistent station polarities.',
        elapsed_seconds=time.monotonic()-started)
    figures(output,rows,pair_data)
    assert hashes=={str(p):sha256(p) for p in files}
    results['inputs_unchanged']=True
    (output/'results.json').write_text(json.dumps(results,indent=2,allow_nan=False)+'\n')
    report=['# Independent station-pair delay scan',
        'Training and validation only. No neural-network fitting, sigmoid, Optuna, or fitted voxel variables. '
        'Geometry is used solely to export fixed reference travel times, as explicitly authorized.',
        results['sign'],results['physical_range'],results['wide_range'],results['certificate'],results['lower_bound'],
        table(['Band','Split','Range','Pairs','Observations','Initial loss','Same polarity minimum','Opposite minimum','Either minimum','Certified either lower bound'],
            [[r['band'],r['split'],r['range'],r['pairs'],r['observations']]+[f"{r[key]:.9f}" for key in ('initial_cross','same','opposite','either','either_certified')] for r in summary]),
        f"Maximum numerical agreement error with production cross_loss: {max_error:.6g}. Maximum global certificate gap: {results['max_global_certificate_gap']:.6g}.",
        'FFT frequency grids produce repeated alias minima. Reported delay is the selected minimizing alias closest to the reference, '
        'within each search interval. A small minimum does not identify a unique physical delay. Increasing the search range may '
        'include more equivalent aliases without reducing the minimum.',
        'Observed phases and frequency axes: observed_phases.npz, keyed by pair_index from pair_results.csv. '
        'Every accepted selected pair/band/range is listed in pair_results.csv. Example curves show the best, median, worst, '
        'and largest polarity improvement in each band; the full plots are in loss_vs_delay_examples.pdf.',
        '![Minimum losses](minimum_loss_histograms.png)','![Example loss curves](loss_vs_delay_example.png)']
    (output/'report.md').write_text('\n\n'.join(report)+'\n')
    print('Completed:',output,flush=True)


if __name__=='__main__':main()
