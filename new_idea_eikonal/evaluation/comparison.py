"""Reject comparisons that differ in data, physical assumptions or common settings."""
import json
from pathlib import Path

def compare(first: Path,second: Path):
    a=json.loads((first/'manifest.json').read_text());b=json.loads((second/'manifest.json').read_text())
    for field in ('protocol_id','input_id','training_ids','validation_ids','test_ids'):
        if a[field]!=b[field]:raise ValueError(f'Uncontrolled comparison: {field} differs')
    if a['method']==b['method']:raise ValueError('Expected two different optimizer kernels')
    return dict(protocol_matched=True,
                runs={a['method']:json.loads((first/'final_metrics.json').read_text()),
                      b['method']:json.loads((second/'final_metrics.json').read_text())},
                caveat='Adaptive TPE with equal seeds/budgets can propose different candidates after differing scores. Use fixed_candidates_json for identical proposals; time and solves are reported separately.')
