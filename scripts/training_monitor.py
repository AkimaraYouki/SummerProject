#!/usr/bin/env python3
"""Keep comparable runs in one TensorBoard. Does not stop other TensorBoards."""
import argparse
import fcntl
import os
from pathlib import Path
import re
import signal
import socket
import subprocess
import sys
import time
import urllib.request

PROJECT=Path('/media/parksuho/Extreme SSD/parksuho/open_duck_mini_isaaclab')
LAB=Path.home()/'Desktop/IsaacLab'
STATE=Path.home()/'.local/state/openduck'
URL='http://127.0.0.1:6006/'


def refresh_links(logroot, farm):
    farm.mkdir(parents=True,exist_ok=True)
    count=0
    for p in sorted(logroot.iterdir()):
        if not p.is_dir():continue
        m=re.search(r'_imitation_v(\d+)',p.name)
        if not ((m and int(m[1])>=26) or '_friction_' in p.name):continue
        # Directory names preserve run identity and do not overwrite repetitions.
        q=farm/p.name
        if not q.is_symlink() and q.exists():continue
        if q.is_symlink() and q.resolve()!=p.resolve():q.unlink()
        if not q.exists():q.symlink_to(p,target_is_directory=True)
        count+=1
    return count


def ready():
    try:
        with urllib.request.urlopen(URL,timeout=1) as r:return r.status==200
    except OSError:return False


def ensure(open_browser=False):
    result=subprocess.run(['systemctl','--user','start','duck-tensorboard.service'],capture_output=True,text=True)
    if result.returncode:
        raise RuntimeError('TensorBoard service failed: '+result.stderr.strip())
    if open_browser:
        clean=dict(os.environ)
        for key in ('PYTHONHOME','PYTHONPATH','LD_LIBRARY_PATH'):
            clean.pop(key,None)
        subprocess.Popen(['xdg-open',URL],env=clean,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    return URL


def serve():
    STATE.mkdir(parents=True,exist_ok=True)
    lock=(STATE/'tensorboard.lock').open('w')
    try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:return
    farm=STATE/'tensorboard_runs'
    refresh_links(PROJECT/'logs/rsl_rl/open_duck_mini_v2_joystick',farm)
    if ready():raise SystemExit('Port 6006 already serves HTTP; leave that process untouched')
    env=dict(os.environ);env.pop('PYTHONPATH',None);env.pop('CONDA_PREFIX',None)
    child=subprocess.Popen([str(LAB/'_isaac_sim/python.sh'),'-m','tensorboard.main',
                            '--logdir',str(farm),'--host','127.0.0.1','--port','6006',
                            '--reload_interval','5','--load_fast=false'],env=env)
    stopped=False
    def stop(*_):
        nonlocal stopped
        stopped=True
        child.terminate()
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    try:
        while not stopped and child.poll() is None:
            refresh_links(PROJECT/'logs/rsl_rl/open_duck_mini_v2_joystick',farm)
            time.sleep(2)
    finally:
        if child.poll() is None:child.terminate()
        child.wait(timeout=10)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('command',choices=['serve','ensure','open'])
    args=ap.parse_args()
    if args.command=='serve':serve()
    else:print(ensure(args.command=='open'))
