"""Reproducible phase entry points using the archived 3D Santorini geometry."""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
import json
from pathlib import Path
import resource
import time

import h5py
import numpy as np
from .model import Paths, anomalies, load_geometry, predict
from .invert import fit, allowable, RMSE

RADII = np.array([0,25,50,100,250,500,750,1000,2000])
ORIGINS = [0,.01,.025,.05,.1,.25,.5,1.]


def csv_rows(file, rows):
    with open(file, 'w', newline='') as f:
        writer=csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)


def support(lengths):
    return {k for pair in lengths for path in pair for k,v in path.items() if v>0}


def diff_by_event(x,pairs):
    chunks=[]
    for event in np.unique(pairs[:, 0]):
        values=x[pairs[:, 0]==event]
        i,j=np.triu_indices(len(values),1)
        chunks.append(values[i]-values[j])
    return np.concatenate(chunks)


def save_routes(group, geometry, times):
    coords=group.create_group('routes')
    for j,(legset,lengths,tau) in enumerate(zip(*geometry,times)):
        row=coords.create_group(str(j))
        row['time_s']=tau
        for i,(path,v) in enumerate(zip(legset,lengths)):
            g=row.create_group(str(i))
            g['nodes']=path
            g['voxels']=list(v)
            g['length_km']=list(v.values())


def jacobian_check(engine, truth, x, r, pairs, archive):
    zero=predict(engine,truth,x,r,pairs)
    rng=np.random.default_rng(42)
    d=truth*rng.normal(size=len(truth))*.1
    analytic=zero[1] @ d
    rows=[]
    for h in (.01,.001,.0001,.00001):
        for frozen in (True,False):
            kw={'paths':zero[3]} if frozen else {}
            a=predict(engine,truth+h*d,x,r,pairs,**kw)
            b=predict(engine,truth-h*d,x,r,pairs,**kw)
            same=np.array([v==w==z for v,w,z in zip(zero[3][0],a[3][0],b[3][0])])
            fd=(a[0]-b[0])/(2*h)
            rows.append(dict(step=h,frozen=frozen,absolute_rms_ms=1000*RMSE(fd-analytic),
                             relative_rms=RMSE(fd-analytic)/RMSE(fd),unchanged_route_fraction=same.mean(),
                             unchanged_relative_rms=RMSE((fd-analytic)[same])/RMSE(fd[same]) if same.any() else np.nan))
    archive['analytic_direction_s']=analytic
    return rows


def spatial(engine, truth, x, r, pairs, directions, archive):
    baseline=predict(engine,truth,x,r,pairs)
    old=support(baseline[3][1])
    save_routes(archive.create_group('zero'),baseline[3],baseline[4])
    rows=[]
    for direction,vector in directions.items():
        for radius in RADII:
            moved=x+radius/1000*vector
            result=predict(engine,truth,moved,r,pairs) if radius else baseline
            delta=result[0]-baseline[0]
            current=support(result[3][1])
            group=archive.create_group(f'{direction}/{radius}')
            group['sources_km']=moved
            group['delta_peak_s']=delta
            group['peak_margin']=result[2]
            group['active_voxels']=sorted(current)
            group['path_count']=[len(leg) for leg in result[3][0]]
            for key, matrix in [('jacobian',result[1])]:
                g=group.create_group(key)
                g['data'],g['indices'],g['indptr']=matrix.data,matrix.indices,matrix.indptr
                g.attrs['shape']=matrix.shape
            if direction=='random' and radius in (500,2000):
                save_routes(group,result[3],result[4])
            norm=lambda a: np.sqrt(a.multiply(a).sum())
            rows.append(dict(direction=direction,radius_m=radius,absolute_rms_ms=1000*RMSE(delta),
                             differential_rms_ms=1000*RMSE(diff_by_event(delta,pairs)),
                             new_voxels=len(current-old),lost_voxels=len(old-current),
                             common_percent=100*len(old&current)/len(old|current),
                             changed_routes=np.mean([a!=b for a,b in zip(baseline[3][0],result[3][0])]),
                             relative_jacobian_change=norm(result[1]-baseline[1])/norm(baseline[1]),
                             low_peak_margin_count=np.count_nonzero(result[2]<.05)))
    return rows


def origin_check(engine, truth, x, r, pairs):
    baseline=predict(engine,truth,x,r,pairs)
    rows=[]
    for offset in sorted(set(ORIGINS+[-v for v in ORIGINS])):
        value=predict(engine,truth,x,r,pairs,origin=np.full(len(x),offset),paths=baseline[3])[0]
        delta=value-baseline[0]
        rows.append(dict(offset_s=offset,absolute_shift_mean_s=delta.mean(),
                         absolute_shift_error_ms=1000*RMSE(delta-offset),
                         differential_change_ms=1000*RMSE(diff_by_event(delta,pairs))))
    return rows


def metrics(fitted, truth, ref, sources, origin, observed, pairs, initial, seconds):
    model, x, t, pred, diagnostics, history, _, active, residual=fitted
    d=model-truth
    return dict(relative_l2_percent=100*np.linalg.norm(d)/np.linalg.norm(truth),
                reference_l2_percent=100*np.linalg.norm(ref-truth)/np.linalg.norm(truth),
                waveform_peak_rmse_ms=1000*RMSE(residual),
                hypocenter_rms_m=1000*np.sqrt(np.mean(np.sum((x-sources)**2,axis=1))),
                origin_rms_ms=1000*RMSE(t-origin),maximum_voxel_error_ms_per_km=1000*max(abs(d)),
                improved_voxels_percent=100*np.mean(abs(d)<abs(ref-truth)),
                active_voxels=int(active.sum()),new_voxels=len(support(pred[3][1])-initial),
                lost_voxels=len(initial-support(pred[3][1])),
                accepted_iterations=len(history),seconds=seconds,
                process_peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
                **{k:v for k,v in diagnostics.items() if np.isscalar(v)})


def run_fit(group, engine, ref, truth, sources, initial, stations, pairs, target, origin,
            joint=False, iterations=3, full=True):
    began=time.monotonic()
    start=support(engine.trace(ref,initial,stations,pairs)[1])
    fitted=fit(engine,ref,initial,stations,pairs,target,joint,iterations)
    row=metrics(fitted,truth,ref,sources,origin,target,pairs,start,time.monotonic()-began)
    save_fit(group, fitted, row, target, pairs, full)
    return row,fitted


def save_fit(group, fitted, row, target, pairs, full=True):
    for name,value in [('model',fitted[0]),('sources_km',fitted[1]),('origin_s',fitted[2]),
                       ('history_step_rms_route_change_linearization_error',fitted[5]),
                       ('observations_s',target),('fit_absolute_s',fitted[3][0]+fitted[2][pairs[:,0]])]:
        group.create_dataset(name,data=value,compression="gzip")
    for name,value in fitted[4].items():
        if np.isscalar(value):
            group.attrs[name]=value
        elif full:
            group.create_dataset(name,data=value,compression="gzip")
    group.attrs.update(row)
    if full:
        group['active'] = fitted[7]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    home=Path(__file__).parent
    parser.add_argument('stage', choices=['ab','c','d','e','ranges','wave'])
    parser.add_argument('--output',type=Path,default=home/'results')
    parser.add_argument('--pilot',type=Path,default=home.parent/'straight_ray_svd/results/pilot/results.h5')
    parser.add_argument('--boundaries',type=Path,default=Path('~/Events/2026_12_07_13_05_47/boundaries.hd5').expanduser())
    parser.add_argument('--workers',type=int,default=5)
    parser.add_argument('--draws',type=int,default=30)
    parser.add_argument('--critical-draws',type=int,default=100)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    grid,ref,profile,names,x,receivers,pairs=load_geometry(args.pilot,args.boundaries,200)
    r=np.asarray([pt for _,pt in receivers])
    engine=Paths(grid)
    unit=np.random.default_rng(72).normal(size=x.shape)
    unit/=np.linalg.norm(unit,axis=1)[:,None]
    media=anomalies(engine.xyz,ref,x[:10])
    output=args.output
    stage=args.stage
    partial=output/f'{stage}.partial.h5'
    with h5py.File(partial,'w') as archive:
        archive.attrs.update(reference_profile=profile,frequency_hz=engine.frequency,
                             pilot=str(args.pilot),boundaries=str(args.boundaries))
        static={'centers_km':engine.xyz,'reference_s_per_km':ref,'catalog_sources_km':x,
                'station_names':np.asarray([station for station,_ in receivers],dtype='S'),
                'stations_km':r,'pairs':pairs,'event_names':np.asarray(names,dtype='S'),
                'shape':grid.shape,'spacing_km':grid.spacing,'origin_km':grid.origin,
                'random_unit_vectors':unit}
        for name,value in (static|media).items():
            archive[name]=value
        rows=[]
        for medium,truth in media.items():
            n=5 if stage in ('ab','c') else 2
            if stage in ('e','ranges','wave','d') and medium=='multiple':
                continue
            g=archive.create_group(medium+'_runs')
            p=pairs[pairs[:,0]<n]
            points=x[:n]
            origin=np.random.default_rng(74).uniform(-.5,.5,len(x))
            if stage=='ab':
                for key, data in [
                    ('jacobian',jacobian_check(engine,truth,points,r,p,g.create_group('jacobian'))),
                    ('spatial',spatial(engine,truth,points,r,p,{'random':unit[:n]}|
                                       {axis:d for axis,d in zip('xyz',np.eye(3))},g.create_group('spatial'))),
                    ('origin',origin_check(engine,truth,points,r,p))]:
                    csv_rows(output/f'{key}_{medium}.csv',data)
            elif stage=='c':
                target=predict(engine,truth,points,r,p,origin=origin)[0]
                for radius in RADII:
                    for joint in (False,True):
                        new=points+radius/1000*unit[:n]
                        case=g.create_group(f'{radius}/{int(joint)}')
                        row,_=run_fit(case,engine,ref,truth,points,new,r,p,target,origin[:n],joint)
                        rows.append(dict(medium=medium,radius_m=radius,joint=joint)|row)
                        print(stage, medium,radius,joint,round(row['relative_l2_percent'],4),flush=True)
                        csv_rows(output/'c.csv',rows)
            elif stage=='e':
                time_all=predict(engine,truth,x,r,pairs,origin=origin)[0]
                for n in (2,5,10,20,50,100,200):
                    if n>len(x):
                        continue
                    p=pairs[pairs[:,0]<n]
                    target=time_all[:len(p)]
                    for draw in range(3):
                        offsets=np.random.default_rng(8100+draw).normal(size=x.shape)
                        offsets/=np.linalg.norm(offsets,axis=1)[:,None]
                        new=x[:n]+.5*offsets[:n]
                        case=g.create_group(f'{n}/{draw}')
                        row,_=run_fit(case,engine,ref,truth,x[:n],new,r,p,target,origin[:n],iterations=2)
                        rows.append(dict(events=n,draw=draw,radius_m=500)|row)
                        csv_rows(output/'e.csv',rows)
                    stack=np.array([g[f'{n}/{draw}/model'][:] for draw in range(3)])
                    for k,v in [('std',stack.std(axis=0,ddof=1)),('mean',stack.mean(axis=0)),
                                ('median',np.median(stack,axis=0))]:
                        g[f'{n}/{k}']=v
                    print(stage,n,flush=True)
            elif stage=='ranges':
                target=predict(engine,truth,points,r,p,origin=origin)[0]
                row, result=run_fit(g,engine,ref,truth,points,points+.25*unit[:n],r,p,target,origin[:n])
                model,_,_,_,_,_,projected,active,residual=result
                low,high,budget=allowable(model,ref,projected,active,residual)
                g['minimum_s_per_km'],g['maximum_s_per_km']=low,high
                g['range_s_per_km']=high-low
                g.attrs['linear_residual_budget_s']=budget
                csv_rows(output/'ranges.csv',[dict(voxel=i,minimum_s_per_km=a,maximum_s_per_km=b,width_s_per_km=b-a)
                                             for i,(a,b) in enumerate(zip(low,high))])
            elif stage=='d':
                monte_carlo(g,engine,ref,truth,x,r,p,origin,args,rows)
            else:
                from .wave import independent_wave
                independent_wave(g,grid,engine,ref,truth,points,r,p,origin,args.output)
    partial.replace(output/f'{stage}.h5')


def monte_carlo(g,engine,ref,truth,x,r,p,origin,args,rows):
    n=2
    points=x[:n]
    correct=predict(engine,truth,points,r,p,origin=origin)
    distance=np.zeros((len(p),engine.count))
    radiation=np.ones_like(distance)
    for i, legs in enumerate(correct[3][1]):
        e,_=p[i]
        for j, leg in enumerate(legs):
            distance[i,j]=sum(leg.values())
            initial_ray=engine.xyz[correct[3][0][i][j][0]]-x[e]
            initial_ray/=max(np.linalg.norm(initial_ray),1e-10)
            radiation[i,j]=.35+abs(initial_ray[0]*initial_ray[2])*2
    distance[distance==0]=np.inf
    weights = radiation * np.exp(-distance/70)/np.maximum(distance,1.)
    weights /= np.maximum(weights.max(axis=1,keepdims=True),1e-10)
    cases=[(a,0,'independent',0.) for a in (0,10,25,50,100)]
    cases += [(0,b,'independent',0.) for b in (15,30,60,90,180)]
    cases += [(50,60,'correlated',0.),(100,180,'independent',0.),(0,0,'independent',.10)]
    kwargs=dict(max_workers=args.workers, mp_context=mp.get_context('spawn'),
                initializer=init_draw_worker, initargs=(engine,ref,truth,points,r,p,origin,correct,weights,radiation))
    with ProcessPoolExecutor(**kwargs) as pool:
        for a,b,style,noise in cases:
            key=f'{style}_{a}_{b}_{noise:g}'
            case=g.create_group(key)
            count=1 if (a,b,noise)==(0,0,0) else (args.critical_draws if (a,b)==(100,180) else args.draws)
            for draw,result in enumerate(pool.map(draw_worker,[(a,b,style,noise,d) for d in range(count)])):
                row,fitted,target,amp,phase=result
                group=case.create_group(str(draw))
                save_fit(group,fitted,row,target,p)
                group['amplitudes'],group['phases_rad']=amp,phase
                rows.append(dict(amplitude_percent=a,phase_deg=b,style=style,noise_sigma=noise,draw=draw)|row)
            models=np.array([case[f'{draw}/model'][:] for draw in range(count)])
            case['model_mean']=models.mean(axis=0)
            case['model_median']=np.median(models,axis=0)
            case['model_std']=models.std(axis=0,ddof=1) if count>1 else np.full(len(ref),np.nan)
            case['model_min'],case['model_max']=models.min(axis=0),models.max(axis=0)
            csv_rows(args.output/'d.csv',rows)
            print('d',key,count,flush=True)


def init_draw_worker(engine,ref,truth,points,r,p,origin,correct,weights,radiation):
    global DRAW_INPUTS
    initial=predict(engine,ref,points,r,p)
    DRAW_INPUTS=(engine,ref,truth,points,r,p,origin,correct,weights,radiation,initial)


def draw_worker(spec):
    a,b,style,noise,draw=spec
    engine,ref,truth,points,r,p,origin,correct,weights,radiation,initial=DRAW_INPUTS
    began=time.monotonic()
    rng=np.random.default_rng(2200+draw)
    amp=1+a/100*rng.uniform(-1,1,weights.shape)
    phase=np.deg2rad(b)*rng.uniform(-1,1,weights.shape)
    if style=='correlated':
        amp=.5*amp+.5*weights
        phase=.5*(phase+np.deg2rad(b)*np.where(radiation>.65,1.,-1.))
    target=predict(engine,truth,points,r,p,origin=origin,amplitude=amp,phase=phase,
                   noise=noise,rng=rng,paths=correct[3])[0]
    fitted=fit(engine,ref,points,r,p,target,iterations=2,initial_forward=initial)
    row=metrics(fitted,truth,ref,points,origin[:len(points)],target,p,
                support(initial[3][1]),time.monotonic()-began)
    return row,fitted,target,amp,phase


if __name__=='__main__':
    main()
