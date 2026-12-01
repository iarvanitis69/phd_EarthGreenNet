"""Controlled event-count/frequency experiments, separate from the managed study."""
import argparse
import csv
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
import yaml

from .data import load_rays
from .diagnose_gradients import sha256, table
from .model import EarthGreenNet, cross_loss
from .workflow import prepare_observations, save_checkpoint, save_state, seed_run
from .tune import event_cross
from .configuration import config_path, read_settings


def filter_band(groups, low=.5, high=30., single=None):
    result = {}
    for event,pairs in groups.items():
        selected = []
        for first,second,i,j in pairs:
            frequencies = first.frequencies[i.cpu().numpy()]
            keep = ((frequencies >= low-1e-12)&(frequencies <= high+1e-12) if single is None
                    else np.isclose(frequencies,single,rtol=0,atol=1e-12))
            mask = torch.as_tensor(keep,device=i.device)
            if mask.any():
                selected.append((first,second,i[mask],j[mask]))
        if selected:
            result[event] = selected
    return result


class PackedCross:
    """Batch the unchanged exp(-i2pi*f*T) kernel and production cross_loss."""
    def __init__(self, groups, tensors, voxels, device='cpu'):
        self.events = len(groups)
        self.pairs = sum(len(pairs) for pairs in groups.values())
        if not self.pairs:
            raise ValueError('No accepted frequencies for this selection')
        rays,positions = [],{}
        frequencies,d1,d2,r1,r2 = [],[],[],[],[]
        for pairs in groups.values():
            for first,second,i,j in pairs:
                for ray in (first,second):
                    if id(ray) not in positions:
                        positions[id(ray)] = len(rays)
                        rays.append(ray)
                assert torch.equal(tensors[id(first)][2][i],tensors[id(second)][2][j])
                frequencies.append(tensors[id(first)][2][i])
                d1.append(tensors[id(first)][3][i]);d2.append(tensors[id(second)][3][j])
                r1.extend([positions[id(first)]]*len(i));r2.extend([positions[id(second)]]*len(j))
        paths = np.zeros((len(rays),voxels))
        for row,ray in enumerate(rays):
            np.add.at(paths[row],ray.indices,ray.lengths)
        self.paths = torch.as_tensor(paths,device=device)
        self.frequencies = torch.cat(frequencies)
        self.d1,self.d2 = torch.cat(d1),torch.cat(d2)
        self.r1 = torch.tensor(r1,dtype=torch.long,device=device)
        self.r2 = torch.tensor(r2,dtype=torch.long,device=device)
        self.samples = len(self.frequencies)
        self.support = np.any(paths > 0,axis=0)

    def loss(self,model):
        travel = self.paths @ model.slowness()
        g1 = torch.exp(-2j*math.pi*self.frequencies*travel[self.r1])
        g2 = torch.exp(-2j*math.pi*self.frequencies*travel[self.r2])
        return cross_loss(self.d1,self.d2,g1,g2,reduction='mean')

    def counts(self):
        return dict(events=self.events,pairs=self.pairs,pair_frequency_samples=self.samples,
                    min_frequency_hz=float(self.frequencies.min()),max_frequency_hz=float(self.frequencies.max()))


def check_equivalence(model, packed, groups, tensors):
    original = model.a.detach().clone()
    reports = []
    try:
        for offset in (torch.zeros_like(original),.05*torch.sin(torch.arange(len(original),dtype=original.dtype,device=original.device))):
            with torch.no_grad():model.a.copy_(original+offset)
            reference = sum(event_cross(model,pairs,tensors) for pairs in groups.values())/packed.samples
            reference_gradient = torch.autograd.grad(reference,model.a)[0]
            batched = packed.loss(model)
            batched_gradient = torch.autograd.grad(batched,model.a)[0]
            torch.testing.assert_close(batched,reference,rtol=1e-11,atol=1e-12)
            torch.testing.assert_close(batched_gradient,reference_gradient,rtol=1e-8,atol=1e-10)
            reports.append(dict(loss_absolute_difference=float(torch.abs(batched-reference).detach()),
                gradient_max_absolute_difference=float(torch.max(torch.abs(batched_gradient-reference_gradient)))))
    finally:
        with torch.no_grad():model.a.copy_(original)
    assert model.a.grad is None
    return reports


def run_experiment(number, folder, groups, tensors, grid, profiles, initial_a, settings, epochs,
                   validation, common_validation, band, frequency):
    seed_run(settings['seed'])
    ids,xyz,edges = grid
    packed = PackedCross(groups,tensors,len(ids))
    fit_edges = edges[packed.support[edges].all(axis=1)]
    prior_indices = torch.tensor(np.flatnonzero(packed.support))
    model = EarthGreenNet(*profiles,fit_edges,reference_centered=True)
    with torch.no_grad():model.a.copy_(torch.from_numpy(initial_a))
    equivalence = check_equivalence(model,packed,groups,tensors)
    folder.mkdir()
    save_state(folder/'initial_state.npz',model,ids,xyz)
    optimizer = torch.optim.Adam(model.parameters(),**settings['adam'])
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer,**settings['scheduler'])
    native_validation = PackedCross(validation,tensors,len(ids)) if validation else None
    with torch.no_grad():initial_cross = float(packed.loss(model))
    history = []
    started = time.monotonic()
    with (folder/'history.jsonl').open('w',encoding='utf-8') as stream:
        for epoch in range(1,epochs+1):
            model.train();optimizer.zero_grad(set_to_none=True)
            cross = packed.loss(model)
            if not torch.isfinite(cross):raise ValueError('Nonfinite training loss')
            cross.backward()
            if not torch.isfinite(model.a.grad).all():raise ValueError('Nonfinite gradient')
            row = dict(epoch=epoch,cross_before_update=float(cross.detach()),
                gradient_l2=float(torch.linalg.vector_norm(model.a.grad)),lr=optimizer.param_groups[0]['lr'])
            optimizer.step();scheduler.step()
            model.eval()
            with torch.no_grad():
                row['cross_after_update'] = float(packed.loss(model))
                row['validation_matching_band'] = float(native_validation.loss(model)) if native_validation else None
                row.update({name:float(data.loss(model)) for name,data in common_validation.items()})
            stream.write(json.dumps(row,allow_nan=False)+'\n');stream.flush()
            history.append(row)
            if epoch==1 or epoch%20==0 or epoch==epochs:
                print(json.dumps(dict(experiment=number,**row)),flush=True)
    save_checkpoint(folder/'checkpoint.pt',dict(model=model.state_dict(),optimizer=optimizer.state_dict(),
        scheduler=scheduler.state_dict(),epoch=epochs,seed=settings['seed'],lambda1=0.,lambda2=0.,
        voxel_ids=ids,coordinates_km=xyz,training_events=list(groups),prior_indices=prior_indices))
    save_state(folder/'final_state.npz',model,ids,xyz)
    with torch.no_grad():
        probability = torch.sigmoid(model.a+model.reference_logit)
        slope = probability*(1-probability)
        parameters = dict(a_min=float(model.a.min()),a_max=float(model.a.max()),
            delta_a_l2=float(torch.linalg.vector_norm(model.a-torch.from_numpy(initial_a))),
            sigmoid_min=float(probability.min()),sigmoid_max=float(probability.max()),
            sigmoid_derivative_min=float(slope.min()),
            within_one_percent_of_bound=int(((probability<=.01)|(probability>=.99)).sum()))
    result = dict(experiment=number,band=band,single_frequency_hz=frequency,epochs=epochs,
        lambda1=0.,lambda2=0.,train=packed.counts(),training_events=list(groups),
        validation_matching_band=native_validation.counts() if native_validation else None,
        initial_cross=initial_cross,final_cross=history[-1]['cross_after_update'],
        final_validation_matching_band=history[-1]['validation_matching_band'],
        final_validation_low=history[-1]['validation_low'],final_validation_wide=history[-1]['validation_wide'],
        initial_gradient_l2=history[0]['gradient_l2'],last_pre_update_gradient_l2=history[-1]['gradient_l2'],
        parameters=parameters,equivalence_checks=equivalence,elapsed_seconds=time.monotonic()-started)
    (folder/'results.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    return result,history


def write_report(output,results,histories):
    rows = [[r['experiment'],r['train']['events'],r['band'],r['train']['pairs'],r['train']['pair_frequency_samples'],
        f"{r['initial_cross']:.8g}",f"{r['final_cross']:.8g}",f"{r['final_validation_low']:.8g}",f"{r['final_validation_wide']:.8g}"]
        for r in results]
    headers = ['Experiment','Events','Hz','Pairs','Samples','Initial training cross','Final training cross',
               'Common validation 0.5-2 Hz','Common validation 0.5-30 Hz']
    (output/'report.md').write_text('\n\n'.join(['# Controlled phase-band experiments',
        'All experiments use the same saved initialization, reference bounds, Adam and StepLR, '
        'with lambda1=lambda2=0. All run the full configured epoch budget, without early stopping. '
        'Only already accepted pair frequencies are selected; no FFT, phase interpolation or time-reference changes.',
        table(headers,rows),
        'Training columns use each experiment\'s own events and frequency selection and therefore are not '
        'directly comparable datasets. Both common validation columns use the same validation events and samples '
        'for every model. The exact single training frequency has no validation observations in this dataset; '
        'its matching-band validation is null, without substituting a nearby frequency. No test phases are read.',
        'The batched implementation uses the same physical travel times, complex exponential kernel and '
        'production cross_loss. Its loss and gradients were checked against the event-wise production '
        'implementation at initialization and at a deterministic perturbed state for every experiment.',
        '![Learning curves](learning_curves.png)'])+'\n')
    with (output/'summary.csv').open('w',newline='') as stream:
        writer=csv.writer(stream);writer.writerow(headers);writer.writerows(rows)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,3,figsize=(16,9),layout='constrained')
    for ax,result,history in zip(axes.flat,results,histories):
        epochs=[r['epoch'] for r in history]
        for key,label in (('cross_after_update','Training (selected data)'),('validation_low','Common validation 0.5-2 Hz'),
                          ('validation_wide','Common validation 0.5-30 Hz')):
            ax.plot(epochs,[r[key] for r in history],label=label)
        if min(r['cross_after_update'] for r in history)<.01:ax.set_yscale('log')
        ax.set(title=f"Experiment {result['experiment']}: {result['train']['events']} events, {result['band']} Hz",
               xlabel='Epoch',ylabel='Mean cross loss')
        ax.grid(alpha=.2);ax.legend(fontsize=8)
    fig.savefig(output/'learning_curves.png',dpi=180);plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('reference_run',type=Path)
    parser.add_argument('--epochs',type=int,default=400)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if args.epochs < 1:parser.error('epochs must be positive')
    root=args.reference_run.resolve();output=args.output.resolve()
    settings=read_settings(root)
    datasets=json.loads((root/'datasets.json').read_text())
    source=Path(datasets['input_file']);geometry=Path(datasets['velocity_config'])
    protected=[source,geometry,config_path(root),root/'datasets.json',root/'run.json',
               root/'pilot_training/checkpoint.pt',root/'pilot_training/initial_state.npz']
    fingerprints={str(path):sha256(path) for path in protected}
    record=json.loads((root/'run.json').read_text())['steps']['pilot']['context']
    assert sha256(source)==record['input'] and sha256(geometry)==record['velocity_configuration']
    names=datasets['training']+datasets['validation']
    rays,ids,xyz,edges=load_rays(source,event_ids=names,geometry_config=geometry)
    groups,tensors=prepare_observations(rays,names,'cpu')
    training={name:groups[name] for name in datasets['training']}
    validation={name:groups[name] for name in datasets['validation']}
    eligible={}
    for name,pairs in filter_band(training,high=2.).items():
        if len(pairs)!=len(training[name]):continue
        common=pairs[0][0].frequencies[pairs[0][2].numpy()]
        for first,_,i,_ in pairs[1:]:common=np.intersect1d(common,first.frequencies[i.numpy()])
        if len(common):eligible[name]=float(common.min())
    if len(eligible)<10:raise ValueError('Fewer than ten eligible training events')
    chosen=np.random.default_rng(settings['seed']).choice(sorted(eligible),size=10,replace=False).tolist()
    frequency=eligible[chosen[0]]
    state=torch.load(root/'pilot_training/checkpoint.pt',map_location='cpu',weights_only=False)['model']
    profiles=tuple(state[name].numpy().copy() for name in ('s_min','s_max','s_ref'))
    with np.load(root/'pilot_training/initial_state.npz') as saved:
        np.testing.assert_array_equal(saved['voxel_id'],ids)
        initial_a=saved['a'].copy()
        initial_slowness=saved['slowness_s_per_km'].copy()
    reference_model=EarthGreenNet(*profiles,edges,reference_centered=True)
    with torch.no_grad():reference_model.a.copy_(torch.from_numpy(initial_a))
    np.testing.assert_allclose(reference_model.slowness().detach().numpy(),initial_slowness,rtol=0,atol=1e-15)
    output.mkdir(parents=True,exist_ok=False)
    config=dict(kind='controlled_phase_band_experiments',reference_run=str(root),input_file=str(source),
        epochs=args.epochs,early_stopping=False,lambda1=0.,lambda2=0.,seed=settings['seed'],device='cpu',
        adam=settings['adam'],scheduler=settings['scheduler'],selected_ten_events=chosen,
        software=dict(torch=str(torch.__version__),numpy=np.__version__,dtype='float64',
            source_hashes={name:sha256(Path(__file__).with_name(name)) for name in
                ('phase_experiments.py','model.py','data.py','compact.py','workflow.py','tune.py')}),
        single_event=chosen[0],single_frequency_hz=frequency,
        initial_a_sha256=hashlib.sha256(initial_a.tobytes()).hexdigest(),protected_files=fingerprints)
    (output/'configuration.yaml').write_text(yaml.safe_dump(config,sort_keys=False),encoding='utf-8')
    common_validation={label:PackedCross(filter_band(validation,high=upper),tensors,len(ids))
                       for label,upper in (('validation_low',2.),('validation_wide',30.))}
    config['common_validation']={label:data.counts() for label,data in common_validation.items()}
    config['validation_equivalence_checks']={label:check_equivalence(reference_model,data,
        filter_band(validation,high=2. if label=='validation_low' else 30.),tensors)
        for label,data in common_validation.items()}
    (output/'configuration.yaml').write_text(yaml.safe_dump(config,sort_keys=False),encoding='utf-8')
    experiments=[(chosen[:1],None,frequency),(chosen[:1],2.,None),(chosen[:1],30.,None),
                 (chosen,2.,None),(datasets['training'],2.,None),(datasets['training'],30.,None)]
    results=[];histories=[]
    for number,(events,high,single) in enumerate(experiments,1):
        train=filter_band({event:training[event] for event in events},high=high or 2.,single=single)
        valid=filter_band(validation,high=high or 2.,single=single)
        band=f'{single:.9g}' if single is not None else f'0.5-{high:g}'
        result,history=run_experiment(number,output/f'experiment_{number:02d}',train,tensors,
            (ids,xyz,edges),profiles,initial_a,settings,args.epochs,valid,common_validation,band,single)
        results.append(result);histories.append(history)
        (output/'results.json').write_text(json.dumps(dict(completed=len(results),experiments=results),indent=2)+'\n')
    assert fingerprints=={str(path):sha256(path) for path in protected}
    write_report(output,results,histories)
    print('All experiments completed:',output,flush=True)


if __name__=='__main__':main()
