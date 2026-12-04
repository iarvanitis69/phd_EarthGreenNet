"""Inspected boundaries event.cart/time source and station repetition checks."""
from __future__ import annotations
from datetime import timedelta
import h5py
import numpy as np
from eikonal_inversion.data import document
from ..spacetime.hypoinverse import utc

def consistent(reference_xyz,reference_time,other_xyz=None,other_time=None,settings=None):
    """Reject conflicting repeated estimates; never average source parameters."""
    if other_xyz is not None and not np.allclose(reference_xyz,other_xyz,rtol=0,atol=settings['coordinate_tolerance_km']):
        raise ValueError('Conflicting repeated hypocenter coordinates')
    if other_time is not None and abs((reference_time-other_time).total_seconds())>settings['time_tolerance_seconds']:
        raise ValueError('Conflicting repeated origin times')

def read_origins(folder,settings,event_ids=None):
    """event.json is authoritative; station cart always denotes the RECEIVER.

    Existing station records do not repeat event XYZ/t0. If explicit repeated
    origin fields are encountered, compare them and reject discrepancies.
    The saved station travel_time is checked only as redundant metadata, never
    used to construct either observed P picks or the initial source/origin.
    """
    origins={};audit=dict(events=0,station_records_checked=0,explicit_repetitions=0,
                         travel_time_checks=0,travel_time_inconsistencies=[],
                         source='boundaries.hd5: collections/boundaries/events/<status>/<event>/event.json:data.<status>.cart,time',
                         station_source='station data.<status>.cart, station_p_arrival.time',
                         station_cart_is_receiver=True)
    with h5py.File(folder/'boundaries.hd5','r') as handle:
        for status,events in handle['collections/boundaries/events'].items():
            for eid,record in events.items():
                if event_ids is not None and eid not in event_ids:continue
                if 'event.json' not in record:continue
                values=document(record['event.json'])['data'];event=values.get(status,next(iter(values.values())))
                xyz=np.asarray(event['cart'],dtype=float);t0=utc(event['time'])
                if eid in origins:consistent(origins[eid][0],origins[eid][1],xyz,t0,settings)
                origins[eid]=(xyz,t0,dict(geo=event['geo'],stored_event_id=eid,source='saved preprocessing event.json'))
                audit['events']+=1
                for filename,dataset in record.items():
                    if filename=='event.json':continue
                    doc=document(dataset)
                    if doc.get('type')!='station':continue
                    values=doc['data'];station=values.get(status,next(iter(values.values())))
                    audit['station_records_checked']+=1
                    # Do not mistake station cart/time or waveform window times for origin fields.
                    repeated_xyz=station.get('hypocenter_cart',station.get('event_cart'))
                    repeated_time=station.get('origin_time',station.get('event_time'))
                    if repeated_xyz is not None or repeated_time is not None:
                        consistent(xyz,t0,repeated_xyz,utc(repeated_time) if repeated_time else None,settings)
                        audit['explicit_repetitions']+=1
                    if station.get('travel_time_rule')=='station_p_arrival_minus_event_time':
                        pick=station.get('station_p_arrival',{})
                        if pick.get('time') and isinstance(station.get('travel_time'),(int,float)):
                            difference=(utc(pick['time'])-t0).total_seconds()-station['travel_time']
                            audit['travel_time_checks']+=1
                            if abs(difference)>settings['time_tolerance_seconds']:
                                audit['travel_time_inconsistencies'].append(dict(event=eid,station=station.get('station'),difference_s=difference))
    return origins,audit
