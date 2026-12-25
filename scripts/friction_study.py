#!/usr/bin/env python3
"""Matched friction fine-tuning from one frozen v92 checkpoint.

Each arm starts from the SAME checkpoint/optimizer/seed. Do not interpret a
sequential curriculum as a controlled friction comparison. No robot access.
"""
import argparse
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parent.parent
DEFAULT_ACTIVE=Path('/media/parksuho/Extreme SSD/parksuho/open_duck_mini_isaaclab')
BASE_RUN='2026-09-18_15-40-24_imitation_v92'
ARMS=[('control_025_060',.25,.6),('lower_020_050',.20,.5),('lower_015_040',.15,.4)]


def command(project, lab, checkpoint, name, lo, hi, iterations, envs, seed):
    return ['env','ODM_PROJECT='+str(project),'ODM_ISAACLAB_SH='+str(lab/'isaaclab.sh'),
            'bash',str(project/'scripts/odm'),'train','v92',str(iterations),str(envs),
            '--foreground','--resume-from',str(checkpoint),'--seed',str(seed),
            '--run_name',name,
            f'env.events.physics_material.params.static_friction_range=[{lo},{hi}]',
            f'env.events.physics_material.params.dynamic_friction_range=[{lo},{hi}]']


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--project',type=Path,default=DEFAULT_ACTIVE)
    ap.add_argument('--lab',type=Path,default=Path.home()/'Desktop/IsaacLab')
    ap.add_argument('--iterations',type=int,default=400)
    ap.add_argument('--envs',type=int,default=4096)
    ap.add_argument('--seed',type=int,default=42)
    ap.add_argument('--plan-only',action='store_true')
    ap.add_argument('--skip-evaluation',action='store_true',help='training smoke tests only')
    ap.add_argument('--out',type=Path,required=True)
    args=ap.parse_args()
    if args.iterations<1 or args.envs<1:ap.error('positive iterations/envs required')
    ck=args.project/'logs/rsl_rl/open_duck_mini_v2_joystick'/BASE_RUN/'model_2999.pt'
    if not ck.exists():ap.error(f'checkpoint missing: {ck}')
    args.out.mkdir(parents=True,exist_ok=True)
    lock=(args.out/'study.lock').open('w')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    tag=time.strftime('%Y%m%d_%H%M%S')
    state={'schema':'duck.friction_study.v1','checkpoint':str(ck),'iterations_per_arm':args.iterations,
           'seed':args.seed,'environment_count':args.envs,'started':tag,
           'design':'same checkpoint, optimizer, seed and budget; friction only differs','arms':[]}
    for name,lo,hi in ARMS:
        full=f'friction_{tag}_{name}'
        state['arms'].append({'name':name,'friction':[lo,hi],'run_name':full,'status':'planned',
                             'command':command(args.project,args.lab,ck,full,lo,hi,args.iterations,args.envs,args.seed)})
    def save():
        p=args.out/'study.json';tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(state,indent=2));tmp.replace(p)
    save()
    if args.plan_only:
        print(json.dumps(state,indent=2));return
    from training_monitor import ensure
    ensure(open_browser=True)
    # Do not collide with an existing Isaac process.
    for entry in Path('/proc').iterdir():
        if not entry.name.isdigit():continue
        try:
            if (entry/'comm').read_text().strip().startswith('python') and b'_isaaclab_launch.py' in (entry/'cmdline').read_bytes():
                raise SystemExit('Isaac process already running; study not started')
        except (OSError,PermissionError):continue
    env=dict(os.environ,TERM='xterm',PYTHONUNBUFFERED='1',PYTHONDONTWRITEBYTECODE='1',ODM_TB_OPENED='1')
    env.pop('PYTHONPATH',None);env.pop('CONDA_PREFIX',None)
    child=None
    def stop(*_):
        if child is not None:os.killpg(child.pid,signal.SIGTERM)
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM,stop)
    try:
        for arm in state['arms']:
            arm.update(status='running',started_wall=time.time());save()
            print('Starting',arm['name'],flush=True)
            with (args.out/(arm['name']+'.log')).open('w') as f:
                child=subprocess.Popen(arm['command'],cwd=args.project,env=env,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
                arm['pid']=child.pid;save();code=child.wait()
            child=None
            arm.update(status='completed' if code==0 else 'failed',exit_code=code,ended_wall=time.time());save()
            if code:raise SystemExit(code)
            log_root=args.project/'logs/rsl_rl/open_duck_mini_v2_joystick'
            runs=list(log_root.glob('*_'+arm['run_name']))
            if len(runs)!=1:raise RuntimeError('cannot identify completed run')
            ckpts=list(runs[0].glob('model_*.pt'))
            latest=max(ckpts,key=lambda p:int(p.stem.split('_')[-1]))
            arm['checkpoint']=str(latest);save()
        if not args.skip_evaluation:
            # Include the unmodified starting policy, plus all matched-budget arms.
            policies=[('original',ck)]+[(a['name'],Path(a['checkpoint'])) for a in state['arms']]
            state['evaluations']=[];save()
            for name,checkpoint in policies:
                dest=args.out/'exports'/name;dest.mkdir(parents=True,exist_ok=True)
                export=[str(args.lab/'_isaac_sim/python.sh'),str(args.project/'scripts/hw/export_onnx.py'),
                        '--checkpoint',str(checkpoint),'--out',str(dest/'policy.onnx')]
                with (dest/'export.log').open('w') as f:
                    child=subprocess.Popen(export,cwd=args.project,env=env,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
                    code=child.wait();child=None
                if code:raise RuntimeError(f'export failed: {name}')
                for floor in (.2,.4,.6):
                    for seed in (42,43,44):
                        out=args.out/'evaluation'/f'{name}_mu{floor:.1f}_seed{seed}.npz'
                        out.parent.mkdir(parents=True,exist_ok=True)
                        ev={'policy':name,'friction':floor,'seed':seed,'out':str(out),'status':'running'}
                        state['evaluations'].append(ev);save()
                        cmd=[str(args.lab/'isaaclab.sh'),'-p',str(args.project/'scripts/gait_compare.py'),
                             '--checkpoint',str(checkpoint),'--task','Isaac-OpenDuckMini-Joystick-V92-v0',
                             '--num_envs','4','--num_steps','500','--seed',str(seed),'--headless','--out',str(out)]
                        with out.with_suffix('.log').open('w') as f:
                            child=subprocess.Popen(cmd,cwd=args.project,env=dict(env,ODM_FRIC=str(floor)),
                                                   stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
                            code=child.wait();child=None
                        ev.update(status='completed' if code==0 else 'failed',exit_code=code);save()
                        if code:raise RuntimeError(f'evaluation failed: {out}')
    except KeyboardInterrupt:
        if child is not None:
            os.killpg(child.pid,signal.SIGTERM);child.wait(timeout=15)
        for arm in state['arms']:
            if arm['status']=='running':arm['status']='interrupted'
        save();raise SystemExit(130)
    print('Fine-tuning complete. Evaluate all arms on the same fixed friction values and repeated seeds.',flush=True)


if __name__=='__main__':main()
