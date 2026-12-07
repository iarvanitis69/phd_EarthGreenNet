"""Independent uniform-disk source draws paired between methods and radii."""
import numpy as np


def paired_locations(sources,config):
    rng = np.random.default_rng(config['seed']+813)
    shape = (config['draws_per_nonzero_radius'],len(sources))
    angle = rng.uniform(0,2*np.pi,shape)
    direction = np.stack((np.cos(angle),np.sin(angle)),axis=-1)
    unit_disk = direction*np.sqrt(rng.random(shape))[...,None]
    return {radius: sources[None]+unit_disk*radius/1000 if radius else sources[None].copy()
            for radius in config['radii_m']}


def summarize(models,truth):
    values = np.asarray(models)
    mean = values.mean(axis=0)
    std = values.std(axis=0,ddof=1) if len(values)>1 else np.zeros(values.shape[1])
    return dict(samples=values,mean=mean,std=std,relative_std=std/abs(mean),bias=mean-truth,
                p025=np.percentile(values,2.5,axis=0),p975=np.percentile(values,97.5,axis=0))
