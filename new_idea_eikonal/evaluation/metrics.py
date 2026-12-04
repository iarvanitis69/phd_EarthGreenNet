"""Frozen-field evaluation; never an optimizer call or held-out gradient."""
from __future__ import annotations
import numpy as np
from datetime import timedelta
from ..spacetime.hypoinverse import utc
from ..model.slowness import fields
from ..forward.traveltimes import predicted_arrivals
from ..loss.regularization import spatial_operator

def evaluate(forward,a,events,selected,config):
    """Equal event means of weighted station errors; t0/XYZ remain fixed."""
    if not events:raise ValueError('Cannot evaluate an empty dataset')
    s,_=fields(a,forward.grid);rows=[];mses=[];maes=[]
    for event in events:
        h=selected.get(event.id,event.reference)
        predicted,_=predicted_arrivals(forward,s,event,h);r=predicted-event.observed;w=event.weights/event.weights.sum()
        mse=float(w@(r*r));mae=float(w@np.abs(r));mses.append(mse);maes.append(mae)
        rows.append(dict(event=event.id,stations=event.stations,source=h.xyz,t0_relative_s=h.t0,
                         origin_time_utc=(utc(event.anchor_utc)+timedelta(seconds=h.t0)).isoformat(),
                         UTC_anchor=event.anchor_utc,residual_s=r,predicted_relative_s=predicted,observed_relative_s=event.observed,
                         source_shift_km=float(np.linalg.norm(h.xyz-event.reference.xyz)),
                         origin_shift_s=h.t0-event.reference.t0))
    data=float(np.mean(mses))
    # D already includes normalization: do not normalize a second time.
    D=spatial_operator(forward.grid);spatial=float(np.sum((D@a.ravel())**2))
    prior=float(np.mean((s/forward.grid.reference-1)**2))
    return dict(data=data,RMSE_s=float(np.sqrt(data)),MAE_s=float(np.mean(maes)),spatial=spatial,prior=prior,
                total=data+config['loss']['lambda_spatial']*spatial+config['loss']['lambda_prior']*prior,
                events=len(events),station_observations=sum(len(e.stations) for e in events),event_details=rows)
