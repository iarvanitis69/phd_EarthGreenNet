"""Read live Optuna progress without modifying a running study or its files."""
import json
from pathlib import Path
import sqlite3
from .control import stop_requested
from .strategy import epoch_budget


def optuna_progress(path, settings):
    path = Path(path)
    tuning = settings['optuna']
    maximum = epoch_budget(settings, 'fit')
    patience = tuning.get('early_stopping_patience', 0)
    result = dict(total=tuning['trials'] + 1, completed=0, trials=[], status='pending',
                  stop_supported=False, stop_requested=False, resumable=False)
    try:
        manifest = json.loads((path/'run.json').read_text(encoding='utf-8'))
        record = manifest['steps'].get('optuna', {})
        result['status'] = record.get('status', 'pending')
        result['stop_supported'] = record.get('stop_supported', False)
        result['stop_requested'] = stop_requested(path)
        result['resumable'] = (record.get('status') == 'stopped' and record.get('resume_supported') is True
                               and bool(record.get('resume_files')))
    except (OSError, ValueError, KeyError):
        pass
    database = path/'optuna/study.sqlite3'
    if not database.is_file():
        return result
    try:
        with sqlite3.connect(database.resolve().as_uri()+'?mode=ro', uri=True, timeout=.1) as db:
            trials = db.execute('SELECT trial_id,number,state FROM trials ORDER BY number').fetchall()
            attributes = {}
            for identity, key, value in db.execute('SELECT trial_id,key,value_json FROM trial_user_attributes'):
                attributes.setdefault(identity, {})[key] = json.loads(value)
    except (OSError, sqlite3.Error, ValueError):
        result['message'] = 'Waiting for study data...'
        return result
    for identity, number, state in trials:
        attrs = attributes.get(identity, {})
        rows = []
        history = path/'optuna'/f'trial_{number:03d}'/'history.jsonl'
        try:
            for line in history.read_text(encoding='utf-8').splitlines():
                try:
                    row = json.loads(line)
                except ValueError:
                    continue  # The worker may still be writing the final line.
                if 'epoch' in row and 'validation_cross' in row:
                    rows.append(row)
        except OSError:
            pass
        eligible = [row for row in rows if row.get('selection_eligible', True)]
        best = min(eligible, key=lambda row: row['validation_cross']) if eligible else None
        epoch = rows[-1]['epoch'] if rows else 0
        waiting = rows[-1].get('epochs_without_improvement', epoch - best['epoch'] if best else 0) if rows else 0
        early = bool(patience and best and waiting >= patience)
        if attrs.get('stop_reason') == 'user_stop':
            stop = 'Stopped by user'
        elif state == 'COMPLETE':
            stop = 'Early stopping' if early else 'Max epochs'
            result['completed'] += 1
        elif state in ('FAIL', 'PRUNED'):
            stop = state
        elif result['status'] in ('failed', 'stale', 'stopped'):
            stop = 'Interrupted'
        elif result['stop_requested'] and state == 'RUNNING':
            stop = 'Stop requested - saving epoch'
        elif early:
            stop = 'Early stopping - saving'
        else:
            stop = 'Running' if state == 'RUNNING' else state
        result['trials'].append(dict(number=number, baseline=attrs.get('baseline', False), state=state,
            frequency_substage=rows[-1].get('frequency_substage') if rows else None,
            last_record=rows[-1] if rows else {}, epoch=epoch, maximum=maximum, patience=patience, waiting=waiting, stop=stop,
            validation_cross=rows[-1]['validation_cross'] if rows else None,
            best_epoch=best['epoch'] if best else None, best_cross=best['validation_cross'] if best else None))
    return result
