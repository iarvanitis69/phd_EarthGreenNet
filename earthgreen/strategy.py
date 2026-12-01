"""Frequency selection and epoch schedules; physics and loss definitions are unchanged."""
from copy import deepcopy
import math

import torch

DEFAULT_BANDS = ((.5,2.),(.5,5.),(.5,10.),(.5,20.),(.5,30.))


def default_strategy():
    return dict(name='standard', full_band=[.5,30.], stages=[
        dict(low_hz=low,high_hz=high,pilot_epochs=20,epochs=80) for low,high in DEFAULT_BANDS])


def strategy_config(settings):
    result=deepcopy(settings.get('training_strategy',default_strategy()))
    if not isinstance(result,dict):
        raise ValueError('training_strategy must be a mapping')
    if result.get('name') not in ('standard','frequency_continuation'):
        raise ValueError('Training strategy must be standard or frequency_continuation')
    if result.get('full_band',[.5,30.]) != [.5,30.]:
        raise ValueError('Full evaluation band must remain [0.5, 30] Hz')
    result['full_band']=[.5,30.]
    stages=result.get('stages',default_strategy()['stages'])
    if not isinstance(stages,list) or len(stages)!=5:
        raise ValueError('Frequency Continuation requires exactly five substages')
    previous=None
    for row in stages:
        if not isinstance(row,dict) or not all(key in row for key in ('low_hz','high_hz','pilot_epochs','epochs')):
            raise ValueError('Each substage requires low_hz, high_hz, pilot_epochs and epochs')
        low,high=row['low_hz'],row['high_hz']
        if not all(isinstance(v,(int,float)) and not isinstance(v,bool) and math.isfinite(v) for v in (low,high)) or not .5<=low<high<=30:
            raise ValueError('Frequency ranges require 0.5 <= low < high <= 30 Hz')
        if previous and (low>previous[0] or high<=previous[1]):
            raise ValueError('Each continuation band must contain and extend the previous band')
        for key in ('pilot_epochs','epochs'):
            if type(row[key]) is not int or row[key]<1:raise ValueError('Substage epoch budgets must be positive integers')
        previous=(low,high)
    if list(previous)!=result['full_band']:raise ValueError('Last continuation substage must use the full band')
    result['stages']=stages
    return result


def epoch_budget(settings,purpose):
    strategy=strategy_config(settings)
    if strategy['name']=='frequency_continuation':
        return sum(row['pilot_epochs' if purpose=='pilot' else 'epochs'] for row in strategy['stages'])
    return settings['exploration' if purpose=='pilot' else 'optuna']['epochs']


def frequency_plan(settings,purpose,epochs):
    if type(epochs) is not int or epochs<1:
        raise ValueError('Training epochs must be a positive integer')
    strategy=strategy_config(settings)
    if strategy['name']=='standard':return [dict(index=1,low_hz=.5,high_hz=30.,epochs=epochs,start=1,end=epochs)]
    result=[];start=1
    for index,row in enumerate(strategy['stages'],1):
        budget=row['pilot_epochs' if purpose=='pilot' else 'epochs']
        end=start+budget-1
        if start>epochs:break
        result.append(dict(index=index,low_hz=row['low_hz'],high_hz=row['high_hz'],epochs=min(end,epochs)-start+1,start=start,end=min(end,epochs)))
        start=end+1
    if len(result)!=5 or result[-1]['end']!=epochs:
        raise ValueError('Continuation budget must reach all five substages and not exceed its configured schedule')
    return result


def select_band(groups,low,high):
    selected={}
    for event,pairs in groups.items():
        keep=[]
        for first,second,i,j in pairs:
            mask=torch.as_tensor((first.frequencies[i.cpu().numpy()]>=low-1e-12)&
                                 (first.frequencies[i.cpu().numpy()]<=high+1e-12),device=i.device)
            if mask.any():keep.append((first,second,i[mask],j[mask]))
        if keep:selected[event]=keep
    return selected


def observation_count(groups):
    return sum(len(pair[2]) for pairs in groups.values() for pair in pairs)
