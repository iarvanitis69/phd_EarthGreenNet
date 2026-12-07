"""Common independent holdouts and spot checks of P derivatives."""
import numpy as np

from .forward_models import ForwardModels
from .iterative_inversion import rms
from .jacobian_wave import WaveJacobians
from .svd_solver import contrasts


def holdout(models, model, split, source, times):
    result = []
    for prediction in ('wave','eikonal'):
        try:
            forecasts = models.predict(prediction,model,source)
            error = rms(contrasts(forecasts)-contrasts(times))
            status = 'ok'
        except ValueError as exc:
            error,status = np.nan,str(exc)
        result.append(dict(split=split,forward=prediction,rmse_s=error,status=status))
    return result


def spot_checks(models,wave,source,full):
    conf, ref = models.config, models.reference
    ids = np.asarray([np.argmax(np.linalg.norm(full,axis=0)),72,12])
    rows = []
    scenarios = [(models,wave,'nominal')]
    for name, options in [('refined',dict(dx=models.dx/2,dt=models.dt/2)),
                          ('extended',dict(padding=models.padding+.8))]:
        candidate = ForwardModels(models.propagate,conf,**options)
        # Discrete point-source pressure has its own scale. Set the same
        # baseline threshold fraction per station in the alternative mesh.
        main = abs(models.wave(ref,source)).max(axis=0)
        candidate.threshold = models.threshold/main*abs(candidate.wave(ref,source)).max(axis=0)
        scenarios.append((candidate,WaveJacobians(candidate),name))
    for sim,numerical,name in scenarios:
        for voxel in ids:
            for eps in ((.005,.01,.02,.05) if name=='nominal' else (.01,)):
                actual = numerical.column(ref,source,int(voxel),eps)
                for station, (a,b) in enumerate(zip(actual,full[:,voxel])):
                    rows.append(dict(check=name,voxel=int(voxel),station=station,epsilon=eps,
                                     kernel_km=a,nominal_kernel_km=b,error_km=abs(a-b)))
        if sim is not models:
            models.wave_count += sim.wave_count
            models.wave_seconds += sim.wave_seconds
    return rows


def multi_voxel_checks(models, source, model, jacobian):
    rng = np.random.default_rng(models.config['seed']+903)
    base = models.wave_p(model,source)
    rows = []
    for trial in range(8):
        limit = .0025 if trial%2==0 else .005
        delta = rng.uniform(-limit,limit,size=len(model))*model
        actual = models.wave_p(model+delta,source)-base
        predicted = jacobian@delta
        differential = contrasts(actual[None]-predicted[None])
        rows.append(dict(trial=trial,max_relative_perturbation=limit,
                         wave_actual_rms_s=rms(actual),absolute_rmse_s=rms(actual-predicted),
                         contrast_actual_rms_s=rms(contrasts(actual[None])),contrast_rmse_s=rms(differential)))
    return rows
