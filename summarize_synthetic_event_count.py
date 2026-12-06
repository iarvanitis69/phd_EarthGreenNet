"""Export measured milestones from the synthetic event-count experiment only."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import numpy as np


def summarize(folder: Path) -> list[dict]:
    report=json.loads((folder/'report.json').read_text());rows=[]
    for key,m in sorted(report['milestones'].items(),key=lambda x:int(x[0])):
        r=dict(events=int(key),observations=m['observations'],assimilated_events=m['assimilated_events'],
               arrival_rmse_ms=m['arrival_rmse_ms'],unresolved_events=len(m['unresolved']),status=m['status'])
        for region,terms in m['regions'].items():
            for label,metric in terms.items():
                r[f'{region}_{label}_relative_error_percent']=metric['relative_error_percent']
        r['mean_hypocenter_error_m']=float(np.mean([e['hypocenter_error_m'] for e in m['event_metrics']]))
        r['mean_origin_error_ms']=float(np.mean([e['origin_error_ms'] for e in m['event_metrics']]))
        rows.append(r)
    if not rows:return rows
    with (folder/'comparison.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,3,figsize=(14,4))
    n=[r['events'] for r in rows]
    for ax,region,label in zip(axes,('primary25','all_true_rays','first_shared3'),
                              ('Same 25 cells','Union of true rays at N','Same 3 shared cells')):
        ax.plot(n,[r[f'{region}_estimated_relative_error_percent'] for r in rows],'o-',label='Estimated S')
        ax.plot(n,[r[f'{region}_initial_relative_error_percent'] for r in rows],'s--',label='Initial reference S')
        ax.set_title(label);ax.set_xlabel('Events');ax.set_ylabel('Relative L2 error (%)');ax.set_xscale('log')
        ax.set_xticks([2,5,10,20,50,100],labels=['2','5','10','20','50','100']);ax.grid(alpha=.3);ax.legend()
        for x,r in zip(n,rows):
            if r['unresolved_events']:ax.annotate('*',(x,r[f'{region}_estimated_relative_error_percent']),color='red')
    fig.suptitle('New real-geometry synthetic experiment; * unresolved reprocessing / search budget')
    fig.tight_layout();fig.savefig(folder/'event_count_recovery.png',dpi=180);plt.close(fig)
    return rows


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('folder',type=Path)
    args=p.parse_args();print(json.dumps(summarize(args.folder),indent=2))
