"""Optional shared, nonnegative logarithmic dispersion; legacy models stay intact."""
from copy import deepcopy
from decimal import Decimal
import math

import numpy as np
import torch


DEFAULTS=dict(enabled=False,reference_frequency_hz=4.,beta_min=0.,beta_max=.1,beta_step=.001,sampler='grid')


def dispersion_settings(settings):
    value=settings.get('frequency_dependent_slowness',{})
    if not isinstance(value,dict):raise ValueError('frequency_dependent_slowness must be a mapping')
    result=deepcopy(DEFAULTS);result.update(value)
    if type(result['enabled']) is not bool:raise ValueError('Dispersion enabled must be boolean')
    for key in ('reference_frequency_hz','beta_min','beta_max','beta_step'):
        v=result[key]
        if isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v):raise ValueError(f'Invalid dispersion {key}')
    if result['reference_frequency_hz']<=0 or not 0<=result['beta_min']<=result['beta_max'] or result['beta_step']<=0:
        raise ValueError('Require f0>0, 0<=beta_min<=beta_max and beta_step>0')
    if result['sampler']!='grid':raise ValueError('Beta initialization requires sampler: grid')
    quotient=(Decimal(str(result['beta_max']))-Decimal(str(result['beta_min'])))/Decimal(str(result['beta_step']))
    if quotient!=quotient.to_integral_value():raise ValueError('beta_step must exactly divide beta_max-beta_min')
    return result


def beta_grid(settings):
    value=dispersion_settings(settings)
    low,high,step=(Decimal(str(value[k])) for k in ('beta_min','beta_max','beta_step'))
    return [float(low+i*step) for i in range(int((high-low)/step)+1)]


class FrequencySlowness:
    def initialize_dispersion(self,settings,beta_initial=0.):
        value=dispersion_settings(settings)
        if not math.isfinite(beta_initial) or beta_initial<0:raise ValueError('Initial beta must be nonnegative and finite')
        self.beta=torch.nn.Parameter(torch.tensor(beta_initial,dtype=self.a.dtype,device=self.a.device))
        self.register_buffer('reference_frequency_hz',self.a.new_tensor(value['reference_frequency_hz']))

    def reference_logits(self):
        # The original ray model stores an offset from reference_logit; Eikonal
        # stores the physical logits directly. Neither initialization is reset.
        return self.a+self.reference_logit if hasattr(self,'reference_logit') else self.a

    def dispersion_delta(self,frequencies):
        f=torch.as_tensor(frequencies,device=self.a.device,dtype=self.a.dtype)
        if not torch.isfinite(f).all() or not (f>0).all():raise ValueError('Dispersion requires positive finite frequencies')
        logits=self.reference_logits().flatten()
        shift=self.beta*torch.log(f.reshape(-1,1)/self.reference_frequency_hz)
        return (self.s_max-self.s_min)*(torch.sigmoid(logits-shift)-torch.sigmoid(logits))

    def slowness(self,frequencies=None):
        reference=super().slowness()
        if frequencies is None:return reference  # All regularizers remain at f0.
        f=torch.as_tensor(frequencies,device=self.a.device,dtype=self.a.dtype)
        values=reference.flatten()+self.dispersion_delta(f)
        return values.reshape(tuple(f.shape)+tuple(self.a.shape))

    @torch.no_grad()
    def project_beta(self):
        # Projected Adam admits beta=0 exactly and a nonzero inward gradient there.
        # beta_max restricts the initialization grid, not subsequent training.
        self.beta.clamp_(min=0.)


def dispersive_model(profiles,edges,settings,geometry=None,beta_initial=0.):
    from .architecture import architecture_name
    from .model import EarthGreenNet
    from .eikonal import EikonalEarthGreenNet
    if architecture_name(settings)=='eikonal':
        if geometry is None:raise ValueError('Missing Eikonal geometry')
        model=DispersiveEikonal(profiles,edges,geometry)
    else:
        model=DispersiveRays(*profiles,edges,reference_centered=True)
    model.initialize_dispersion(settings,beta_initial)
    return model


from .model import EarthGreenNet
from .eikonal import EikonalEarthGreenNet,solve,sample


class DispersiveRays(FrequencySlowness,EarthGreenNet):
    def forward(self,voxel_indices,lengths_km,frequencies_hz):
        reference=super(FrequencySlowness,self).slowness()
        time=(lengths_km*reference[voxel_indices]).sum()
        correction=(self.dispersion_delta(frequencies_hz)[:,voxel_indices]*lengths_km).sum(-1)
        # Zero beta reproduces the original sum/kernel exactly, while its beta
        # derivative remains present (no zero-beta shortcut).
        return torch.exp(-2j*torch.pi*frequencies_hz*(time+correction))


class DispersiveEikonal(FrequencySlowness,EikonalEarthGreenNet):
    def event_kernels(self,group,tensors):
        observations={}
        for first,second,i,j in group:
            for ray,indices in ((first,i),(second,j)):
                if id(ray) not in observations:observations[id(ray)]=[ray,[]]
                observations[id(ray)][1].append(indices)
        for value in observations.values():value[1]=torch.unique(torch.cat(value[1]))
        events={ray.event for ray,_ in observations.values()}
        if len(events)!=1:raise ValueError('One Eikonal solve must contain one event')
        event=next(iter(events));geometry=self.geometry
        frequencies=torch.unique(torch.cat([tensors[key][2][indices] for key,(_,indices) in observations.items()]))
        stations=sorted({ray.station for ray,_ in observations.values()})
        times={name:[] for name in stations}
        for frequency in frequencies:
            field=solve(self.slowness(frequency),geometry.sources[event],geometry.origin,geometry.spacing)
            self.solve_count+=1
            for name in stations:
                point=geometry.stations[(event,name)]
                value=field.sum()*0 if np.array_equal(point,geometry.sources[event]) else sample(field,point,geometry.origin,geometry.spacing)
                times[name].append(value)
        times={name:torch.stack(values) for name,values in times.items()}
        kernels={}
        for key,(ray,indices) in observations.items():
            f=tensors[key][2][indices];positions=torch.searchsorted(frequencies,f)
            values=torch.exp(-2j*torch.pi*f*times[ray.station][positions])
            kernels[key]=torch.ones_like(tensors[key][3]).index_copy(0,indices,values)
        return kernels
