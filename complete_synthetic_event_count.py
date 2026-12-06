"""Run all nested cohorts, export the comparison and audit saved numerical results."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import traceback
import sys
import h5py
import numpy as np
import yaml
from scipy.special import expit

from synthetic_event_count import main,load_dataset,restore,raw_losses,atomic_json,SIZES
from synthetic_fast_forward import FastEikonal
from reprocess_fixed_shared_synthetic import region_error
from incremental_eikonal_inversion.search import bounds
from incremental_eikonal_inversion.verification import code_id
from summarize_synthetic_event_count import summarize
from eikonal_observability import RotatingTrialConsole


def audit_results(folder: Path) -> dict:
    """Independent read-only recomputation; never run Optuna during this audit."""
    c=yaml.safe_load((folder/'configuration.yaml').read_text())
    grid,events,true_h,truth,primary,shared3,true_cells,_=load_dataset(folder,c)
    report=json.loads((folder/'report.json').read_text());solver=FastEikonal(grid,c['solver']);rows=[]
    assert set(map(str,SIZES))<=report['milestones'].keys()
    for n in SIZES:
        state,_=restore(folder/f'result_{n:03d}_events.hd5',grid,c)
        mask=np.zeros(grid.shape,dtype=bool)
        for e in events[:n]:mask.ravel()[true_cells[e.id]]=True
        expected=report['milestones'][str(n)]
        for key,m in dict(primary25=primary,first_shared3=shared3,all_true_rays=mask).items():
            actual=region_error(state.slowness,truth,m)
            np.testing.assert_allclose(actual['relative_error_percent'],expected['regions'][key]['estimated']['relative_error_percent'],rtol=0,atol=1e-10)
        losses=raw_losses(state,events[:n],solver);mse=float(np.mean(list(losses.values())))
        np.testing.assert_allclose(mse,expected['arrival_mse'],rtol=0,atol=1e-10)
        assert all(bounds(solver,e,c).contains(state.hypotheses[e.id]) for e in events[:n])
        with h5py.File(folder/f'result_{n:03d}_events.hd5','r') as h:
            np.testing.assert_array_equal(h['model/truth'][:],truth)
            np.testing.assert_allclose(h['model/slowness'][:],grid.minimum+(grid.maximum-grid.minimum)*expit(h['model/a'][:]),rtol=0,atol=1e-15)
        rows.append(dict(events=n,saved_slowness_and_arrival_metrics_reproduced=True,all_sources_within_original_bounds=True,
            unresolved_events=len(expected['unresolved'])))
    assert code_id()==report['core_code_id']
    return dict(passed=True,production_code_unchanged=True,regions_constant_across_sizes=True,cohorts=rows,
        all_reprocessing_resolved=all(not r['unresolved_events'] for r in rows),
        interpretation='Numerical output consistency only; unresolved searches remain unresolved, and small arrival loss does not certify recovery.')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--resume',type=Path,required=True)
    args=p.parse_args();folder=args.resume.resolve()
    atomic_json(folder/'background_status.json',dict(status='running',run=str(folder)))
    original_stdout=sys.stdout
    console=RotatingTrialConsole(folder/'diagnostics/console.log') if not sys.stdout.isatty() else None
    if console is not None:sys.stdout=console
    try:
        main(['--resume',str(folder),'--max-events','100'])
        rows=summarize(folder);verification=audit_results(folder)
        atomic_json(folder/'final_output_verification.json',verification)
        atomic_json(folder/'background_status.json',dict(status='finished',experiment_status=json.loads((folder/'report.json').read_text())['status'],
            comparison=str(folder/'comparison.csv'),report=str(folder/'report.html'),verified=verification['passed']))
    except BaseException as exc:
        (folder/'background_error.txt').write_text(traceback.format_exc())
        atomic_json(folder/'background_status.json',dict(status='failed',error=repr(exc),checkpoint=str(folder/'checkpoint.hd5')))
        raise
    finally:
        if console is not None:
            console.close();sys.stdout=original_stdout
