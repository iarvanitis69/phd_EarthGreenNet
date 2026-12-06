"""Sequential event updates with a deduplicated affected-event queue and restart."""
from __future__ import annotations

import json
import logging
from pathlib import Path
import time
import numpy as np
from .engine import AffectedQueue, affected_events
from .evaluation import evaluate, metrics
from .rays import approximate_time, extract
from .search import search
from .state import ModelState
from .storage import save, load, input_id
from .visualization import plots
from .diagnostics import aggregate,save_update


def training_metrics(state, by_id, solver) -> dict:
    residuals = []
    for eid, h in state.hypotheses.items():
        event = by_id[eid]
        field = solver.solve(state, h.xyz)
        residuals.append(h.t0+solver.sample(field, event.receivers)-event.observed)
    return metrics(residuals)


def run(folder: Path, grid, events, splits, solver, config: dict, *, pilot: bool) -> dict:
    """Only training events may commit contributions; checkpoint after each commit.

    The affected queue is checked against ALL active source fields, including
    changes away from old paths. Cost limits produce an explicit incomplete
    status and retain the queue; they do not masquerade as convergence.
    """
    stage = 'pilot' if pilot else 'training'
    target = folder/stage; target.mkdir(parents=True, exist_ok=True)
    by_id = {e.id: e for e in events}
    training = list(splits['training'])
    if pilot:
        chosen = config['processing']['pilot_event_id']
        if chosen:
            if chosen not in training:
                raise ValueError('Configured pilot event is not in the published training split')
            training = [chosen]
        else:
            training = training[:config['processing']['pilot_events']]
    path = target/'checkpoint.hd5'
    fingerprint = input_id(config)
    if path.exists():
        state, meta = load(path, grid, config, solver)
        if meta['input_id'] != fingerprint or meta['training_ids'] != training:
            raise ValueError('Input files or training event membership changed since checkpoint')
    else:
        state = ModelState(grid,config)
        meta = dict(input_id=fingerprint, training_ids=training, next_event=0, queue=[],
                    queue_steps=0, update_index=0, history=[], status='running', wall_s=0.,
                    catalog={eid:dict(xyz=by_id[eid].reference.xyz.tolist(),t0=by_id[eid].reference.t0,
                                       anchor_utc=by_id[eid].anchor_utc) for eid in training})
        save(path, state, config, meta, solver)
    if meta['status'] == 'complete':
        return meta
    queue = AffectedQueue(meta['queue'])
    recover_discovery(state, meta, queue, solver, by_id, config)
    started = time.perf_counter()

    def checkpoint():
        meta['queue'] = list(queue.pending)
        meta['wall_s'] += time.perf_counter()-checkpoint.last
        checkpoint.last = time.perf_counter()
        save(path, state, config, meta, solver)
    checkpoint.last = started

    try:
        if 'initial_training' not in meta:
            initial=[]
            for i,eid in enumerate(training):
                event=by_id[eid];h=event.reference
                field=solver.solve(state,h.xyz)
                initial.append(h.t0+solver.sample(field,event.receivers)-event.observed)
                if i%25==0:
                    logging.info('initial arrival diagnostics event=%d/%d',i+1,len(training))
            meta['initial_training']=metrics(initial);checkpoint()
        while meta['next_event'] < len(training) or queue:
            if queue:
                eid = queue.pending[0]
                if (state.reprocessings.get(eid, 0) >= config['processing']['max_reprocessings_per_event']
                        or meta['queue_steps'] >= config['processing']['max_queue_steps_per_event']):
                    meta['status'] = 'reprocessing_budget_exhausted'; checkpoint()
                    logging.warning('Reprocessing limit reached; unresolved events=%s', list(queue.pending))
                    return meta
                revisiting = True
            else:
                eid = training[meta['next_event']]; revisiting = False
                meta['queue_steps'] = 0
            event = by_id[eid]
            search_folder = target/'searches'/f'{meta["update_index"]:06d}'
            logging.info('stage=%s next=%d/%d event=%s revisit=%s active_rays=%d',
                         stage, meta['next_event']+1, len(training), eid, revisiting, len(state.rays))
            if not revisiting:
                # First locate using the CURRENT model, with no provisional votes.
                initial = search(state, event, by_id, solver, config, search_folder/'locate', adjust_rays=False)
                best = search(state, event, by_id, solver, config, search_folder/'ray_parameters',
                              relocate=False, fixed_hypothesis=initial.hypothesis)
            else:
                h = state.hypotheses[eid]
                field = solver.solve(state, h.xyz)
                residuals = h.t0+solver.sample(field, event.receivers)-event.observed
                params = {sid: state.rays[eid, sid].contribution for sid in event.stations}
                # Within arrival tolerance, refresh geometry/means at the saved
                # spacetime and ray parameters; still certify an exact fixed point.
                from .engine import candidate
                if np.max(abs(residuals)) <= config['processing']['arrival_tolerance_s']:
                    best = candidate(state, event, h, params, by_id, solver, config)
                else:
                    best = search(state, event, by_id, solver, config, search_folder/'joint')
            old_rays = {rid: state.rays.get(rid) for rid in best.transaction.rays}
            changed = best.transaction.changed_cells(config['processing']['changed_slowness_tolerance'])
            best.transaction.commit()
            state.reprocessings[eid] = state.reprocessings.get(eid, 0)+int(revisiting)
            if revisiting:
                queue.pop(); meta['queue_steps'] += 1
            else:
                meta['next_event'] += 1
            meta['update_index'] += 1
            # Save the accepted transition BEFORE any expensive secondary check.
            # On interruption, resume must first discover affected events again.
            meta['pending_discovery'] = changed.tolist(); meta['last_accepted_event'] = eid; checkpoint()
            pending = affected_events(state, changed, solver, by_id, config)
            # The just-updated event has a settled, current ray field. No need to
            # requeue it merely because its own voxels changed.
            pending = [other for other in pending if other != eid]
            if not revisiting:
                # Common spacetime can need revision after its own ray votes
                # change S. Revisit it once if the exact arrivals remain poor.
                residuals = best.hypothesis.t0+solver.sample(best.field, event.receivers)-event.observed
                if np.max(abs(residuals)) > config['processing']['arrival_tolerance_s']:
                    pending.append(eid)
            queue.extend(pending)
            meta.pop('pending_discovery', None)
            train = training_metrics(state, by_id, solver)
            row = dict(update=meta['update_index'], event=eid, training_mse=train['mse'],
                       score=best.score, changed_voxels=len(changed), queue_length=len(queue.pending))
            meta['history'].append(row)
            # Ray-change sets and fixed-path estimates are reviewable per update.
            delta_path = target/'updates'/f'{meta["update_index"]:06d}.json'
            delta_path.parent.mkdir(exist_ok=True)
            delta_path.write_text(json.dumps(dict(event=eid, losses=best.losses,
                approximate_times=best.approximate_times,
                changes={str(rid): {key: sorted(value) for key, value in d.items()}
                         for rid, d in best.transaction.deltas.items()}), indent=2))
            save_update(delta_path.with_suffix('.hd5'),state,best,old_rays,changed)
            checkpoint()
        state.validate()
        meta['training'] = training_metrics(state, by_id, solver)
        valid = [by_id[eid] for eid in splits['validation'] if eid in by_id]
        meta['validation'] = evaluate(state, valid, solver, config, target/'validation', relocate=False)
        meta['status'] = 'complete'; meta['solver_stats'] = dict(solver.stats)
        import resource
        meta['peak_ram_mb']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024
        meta['peak_gpu_memory_mb']=0
        checkpoint()
        ray_change=None
        if 'best' in locals() and best.transaction.rays:
            rid=next(iter(best.transaction.rays));ray_change=(old_rays.get(rid),best.transaction.rays[rid],best.transaction.deltas[rid])
        plots(state, target/'figures', initial=np.zeros(grid.shape), history=meta['history'],
              ray_changes=ray_change,field=best.field if 'best' in locals() else None)
        return meta
    except BaseException:
        checkpoint()
        raise
    finally:
        aggregate(target)


def recover_discovery(state, meta, queue, solver, by_id, config):
    """Replay discovery after a crash between atomic commit and queue update."""
    if 'pending_discovery' in meta:
        affected = affected_events(state, np.asarray(meta['pending_discovery'], dtype=int), solver, by_id, config)
        eid = meta.get('last_accepted_event')
        affected = [other for other in affected if other != eid]
        if eid in by_id and state.reprocessings.get(eid, 0) == 0:
            event = by_id[eid]; h = state.hypotheses[eid]
            field = solver.solve(state, h.xyz)
            if np.max(abs(h.t0+solver.sample(field, event.receivers)-event.observed)) > config['processing']['arrival_tolerance_s']:
                affected.append(eid)
        queue.extend(affected)
        meta.pop('pending_discovery')
