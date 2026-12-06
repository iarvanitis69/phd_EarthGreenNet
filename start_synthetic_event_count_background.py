"""Launch the authorized local experiment from the IDE terminal, with a PID file."""
from __future__ import annotations

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
import signal
import time

ROOT=Path(__file__).resolve().parent


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--resume',type=Path,required=True)
    p.add_argument('--stop',action='store_true',help='Interrupt only the matching saved worker PID; retain its checkpoint')
    args=p.parse_args();folder=args.resume.resolve();pidfile=folder/'background_execution.json'
    if pidfile.exists():
        previous=json.loads(pidfile.read_text());proc=Path('/proc')/str(previous['pid'])/'cmdline'
        if proc.exists():
            command=proc.read_bytes().replace(b'\0',b' ').decode(errors='replace')
            if str(ROOT/'complete_synthetic_event_count.py') in command and str(folder) in command:
                if args.stop:
                    os.kill(previous['pid'],signal.SIGINT)
                    for _ in range(100):
                        if not proc.exists() or not proc.read_bytes():break
                        time.sleep(.1)
                    else:raise RuntimeError('Worker has not acknowledged interruption yet')
                    print(json.dumps(dict(stopped=True,pid=previous['pid'],checkpoint=str(folder/'checkpoint.hd5'))));sys.exit(0)
                raise RuntimeError('The same experiment is already running: '+str(previous['pid']))
    if args.stop:raise RuntimeError('No matching active worker was found; no signal was sent')
    env=dict(os.environ,MPLCONFIGDIR='/tmp/earthgreen_mpl_diagnostics')
    argv=[sys.executable,'-u',str(ROOT/'complete_synthetic_event_count.py'),'--resume',str(folder)]
    with (folder/'background_execution.log').open('a') as log:
        child=subprocess.Popen(argv,cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    record=dict(pid=child.pid,command=argv,run=str(folder),started=datetime.now().astimezone().isoformat())
    pidfile.write_text(json.dumps(record,indent=2));print(json.dumps(record,indent=2))
