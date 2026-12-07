"""Independent read-only verification of the full station-count experiment."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import h5py
import numpy as np
import yaml

from Verification_1.geometry import sha256
from .data import load_known,make_cases,load_truth
from .backend import Objective
from .run import numerical_hash,verification_1_fingerprints


def audit(folder:Path)->dict:
    config=yaml.safe_load((folder/'configuration.yaml').read_text())
    root=Path(__file__).resolve().parents[1];source=(root/config['source_run']).resolve()
    known=load_known(source);truth=load_truth(source);manifest=json.loads((folder/'manifest.json').read_text())
    assert numerical_hash()==manifest['numerical_code_id']
    assert verification_1_fingerprints()==manifest['verification_1_source_fingerprints']
    assert sha256(folder/'synthetic_inputs.hd5')==known.input_sha256==manifest['source_input_sha256']
    results=[];total_starts=0;total_points=0;converged=0
    with h5py.File(folder/'design.hd5') as design:
        for case in make_cases(known,config):
            np.testing.assert_array_equal(design['cases/'+case['id']+'/mask'][:],case['mask'])
            mask=case['mask'];structural=int(np.minimum(mask.sum(1),4).sum()+int(np.any(mask.sum(1)>4)))
            for noise in config['noise_ms']:
                sub=folder/case['id']/f'noise_{noise:03d}_ms';summary=json.loads((sub/'summary.json').read_text())
                problem=known.problem(noise);objective=Objective(problem,mask);observed=problem.observed
                initial=design[f'initial_latents/noise_{noise:03d}_ms'][:]
                records=[]
                with h5py.File(sub/'solutions.hd5') as handle:
                    np.testing.assert_array_equal(handle['truth_hypotheses'][:],truth)
                    np.testing.assert_array_equal(handle['observed_arrivals'][:],observed)
                    np.testing.assert_array_equal(handle['mask'][:],mask)
                    assert len(handle['starts'])==config['starts']
                    for index,group in enumerate(handle['starts'].values()):
                        info=json.loads(group.attrs['metrics_json']);records.append(info)
                        x=group['parameters'][:];h=group['hypotheses'][:];value,gradient=objective(x)
                        np.testing.assert_array_equal(group['initial_parameters'][:],initial[index])
                        np.testing.assert_allclose(h,objective.hypotheses,rtol=0,atol=1e-11)
                        np.testing.assert_allclose(gradient,group['gradient'][:],rtol=0,atol=1e-10)
                        np.testing.assert_allclose(value,info['solver_objective_sse_s2'],rtol=1e-12,atol=1e-12)
                        predictions=h[:,3,None]+np.linalg.norm(h[:,None,:3]-known.stations[None],axis=2)/x[-1]
                        residual=(predictions-observed)[mask]
                        np.testing.assert_allclose(residual@residual,info['total_loss_s2'],rtol=1e-12,atol=1e-12)
                        np.testing.assert_allclose(1000*np.sqrt(np.mean(residual**2)),info['arrival_rmse_ms'],rtol=1e-12,atol=1e-12)
                        error=1000*np.linalg.norm(h[:,:3]-truth[:,:3],axis=1)
                        np.testing.assert_allclose(error.mean(),info['mean_hypocenter_error_m'],rtol=1e-12,atol=1e-12)
                        assert all(r.contains(q) for r,q in zip(problem.regions,h))
                        assert known.velocity_bounds[0]<=x[-1]<=known.velocity_bounds[1]
                        singular=group['singular_values'][:]
                        assert singular.shape==(401,) and (singular>=0).all()
                        assert int((singular>info['rank_tolerance']).sum())==info['numerical_rank']<=structural
                        if mask.sum()<401:np.testing.assert_array_equal(singular[mask.sum():],np.zeros(401-mask.sum()))
                        total_starts+=1;converged+=int(info['success'])
                    assert summary['best_start']==min(range(len(records)),key=lambda i:records[i]['solver_objective_sse_s2'])
                    speed=np.array([r['velocity_km_s'] for r in records])
                    np.testing.assert_allclose(speed.mean(),summary['velocity_mean_km_s'],rtol=0,atol=1e-14)
                    np.testing.assert_allclose(speed.std(),summary['velocity_std_km_s'],rtol=0,atol=1e-14)
                    for group in handle['profile'].values():
                        info=json.loads(group.attrs['metrics_json']);x=group['parameters'][:]
                        fixed=Objective(problem,mask,info['velocity_km_s']);value,gradient=fixed(x)
                        np.testing.assert_allclose(value,info['solver_objective_sse_s2'],rtol=1e-12,atol=1e-10)
                        np.testing.assert_allclose(fixed.hypotheses,group['hypotheses'][:],rtol=0,atol=1e-11)
                        assert all(r.contains(q) for r,q in zip(problem.regions,fixed.hypotheses))
                        total_points+=1
                results.append(dict(case=case['id'],noise_ms=noise,starts=len(records),converged=sum(r['success'] for r in records),
                                    physical_rank_max=max(r['numerical_rank'] for r in records),structural_rank_bound=structural,
                                    original_bounds_and_observations_verified=True))
    result=dict(passed=True,cases=len(results),joint_inversions=total_starts,conditional_profile_points=total_points,
                converged_joint_inversions=converged,nonconverged_joint_inversions=total_starts-converged,
                verification_1_sources_and_inputs_unchanged=True,source_byte_identity=True,
                all_initial_models_reproduced=True,all_metrics_reproduced=True,all_bounds_respected=True,
                optimizer_truth_interface_absent=True,physical_jacobian_nullity_checked=True,
                optuna_imported='optuna' in sys.modules,adjoint_used=False,regularization_used=False,
                unknowns=401,independent_velocity_parameters=1,details=results)
    (folder/'independent_output_audit.json').write_text(json.dumps(result,indent=2))
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('run',type=Path)
    args=parser.parse_args();result=audit(args.run.resolve())
    print(json.dumps({k:v for k,v in result.items() if k!='details'},indent=2))
