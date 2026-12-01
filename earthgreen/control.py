"""Cooperative, execution-scoped stop requests for managed Optuna runs."""
from datetime import datetime
import json
from pathlib import Path
import uuid

STOP_FILE = '.optuna-stop-request.json'


class OptunaStopped(Exception):
    """The user stopped the study after saving the current epoch's results."""


def stop_requested(path):
    path = Path(path)
    try:
        request = json.loads((path/STOP_FILE).read_text(encoding='utf-8'))
        record = json.loads((path/'run.json').read_text(encoding='utf-8'))['steps']['optuna']
        return (record.get('status') == 'running' and record.get('stop_supported') is True
                and bool(record.get('execution_id')) and request.get('execution_id') == record['execution_id'])
    except (OSError, ValueError, KeyError, TypeError):
        return False


def request_stop(path):
    path = Path(path)
    record = json.loads((path/'run.json').read_text(encoding='utf-8'))['steps']['optuna']
    if record.get('status') != 'running' or not record.get('stop_supported') or not record.get('execution_id'):
        raise ValueError('This execution does not support GUI Stop. Start it with the updated GUI.')
    temporary = path/('.stop-'+uuid.uuid4().hex+'.tmp')
    temporary.write_text(json.dumps(dict(execution_id=record['execution_id'],
        requested_at=datetime.now().astimezone().isoformat()))+'\n', encoding='utf-8')
    temporary.replace(path/STOP_FILE)
