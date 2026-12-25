#!/usr/bin/env python3
"""Explicit controller launch, SSH-independent lifetime, and torque release."""
from pathlib import Path
import argparse,json,os,re,signal,subprocess,sys,time

HERE=Path(__file__).resolve().parent
DUCK=HERE/'duck' if (HERE/'duck').exists() else HERE.parent/'duck'
UNIT='duck-robot.service'
LOG=Path.home()/'rl_logs/duck-runtime.log'

def ctl(*args,check=False):
    return subprocess.run(['systemctl','--user',*args],capture_output=True,text=True,check=check,timeout=12)

def status():
    r=ctl('show',UNIT,'-p','ActiveState','-p','SubState','-p','MainPID','-p','Result','-p','ExecMainStatus')
    d=dict(line.split('=',1) for line in r.stdout.splitlines() if '=' in line)
    if not d:d={'ActiveState':'inactive','MainPID':'0'}
    d['log_tail']=''
    if LOG.exists():
        with LOG.open('rb') as f:
            f.seek(0,2);f.seek(max(0,f.tell()-7000));d['log_tail']=f.read().decode(errors='replace')
    if d.get('ActiveState') not in ('active','activating','deactivating'):
        d.update(exit_diagnosis(d['log_tail']))
        # Monitoring owns no motor device. Restore ACKs after any controller exit.
        if not serial_owners():ctl('start','--no-block','duck-bench.service')
    return d

def exit_diagnosis(text):
    latest=text.rsplit('[rl_walk] 정책 로드:',1)[-1]
    brownout=re.findall(r'브라운아웃 정지: 전압 ([\d.]+) V',latest)
    if brownout:return dict(stop_kind='brownout',stop_reason='저전압 정지 · '+brownout[-1]+' V')
    for line in reversed(latest.splitlines()):
        if '치명 하드웨어 에러' in line:return dict(stop_kind='hardware',stop_reason=line.strip())
        if 'Error:' in line or 'Exception:' in line:return dict(stop_kind='error',stop_reason=line.strip())
    return dict(stop_kind='',stop_reason='')

def launch(options):
    if status().get('ActiveState') in ('active','activating'):
        return dict(active=True,already_running=True)
    owners=serial_owners()
    if owners:raise RuntimeError('모터 포트 사용 중: '+','.join(map(str,owners)))
    ctl('reset-failed',UNIT)
    LOG.parent.mkdir(parents=True,exist_ok=True)
    args=['systemd-run','--user','--unit='+UNIT,
          '--property=Restart=no','--property=KillSignal=SIGINT','--property=TimeoutStopSec=8',
          '--property=ExecStopPost=/usr/bin/systemctl --user --no-block start duck-bench.service',
          '--property=WorkingDirectory='+str(Path.home()),
          '--property=StandardOutput=append:'+str(LOG),'--property=StandardError=append:'+str(LOG),
          '--setenv=PYTHONUNBUFFERED=1',sys.executable,str(DUCK),'robot','--gui-confirmed','--seconds','0',*options]
    r=subprocess.run(args,capture_output=True,text=True,timeout=12)
    if r.returncode:raise RuntimeError(r.stderr or r.stdout)
    return dict(active=True,already_running=False)

def serial_owners():
    owners=[]
    for proc in Path('/proc').glob('[0-9]*'):
        try:
            if proc.stat().st_uid!=os.getuid():continue
            for fd in (proc/'fd').iterdir():
                if os.path.realpath(fd)=='/dev/ttyUSB0':owners.append(int(proc.name));break
        except OSError:continue
    return owners

def stop():
    ctl('stop',UNIT)
    # Also support a controller started by the earlier SSH/CLI entrypoint.
    subprocess.run([sys.executable,str(DUCK),'hold'],capture_output=True,text=True,timeout=3)
    ctl('start','duck-bench.service')
    return dict(stopped=True)

def release():
    script=Path.home()/'estop.py'
    if not script.exists():raise RuntimeError('Jetson estop.py missing')
    def off():subprocess.run([sys.executable,str(script)],capture_output=True,text=True,check=True,timeout=3)
    off()
    stop()
    # The second OFF is after the controller exits, preventing a late re-arm.
    off()
    sys.path.insert(0,str(Path.home()))
    import rustypot
    from rustypot_hwi import IDS,BAUD
    io=rustypot.Xl430PyController('/dev/ttyUSB0',BAUD,.15)
    torque=list(io.sync_read_torque_enable(IDS))
    if len(torque)!=14 or any(torque):raise RuntimeError('14축 토크 OFF 읽기 확인 실패')
    result=dict(torque_off=True,torque=torque,wall_ns=time.time_ns())
    p=Path.home()/'rl_logs/releases';p.mkdir(parents=True,exist_ok=True)
    (p/(str(result['wall_ns'])+'.json')).write_text(json.dumps(result))
    return result

def main():
    ap=argparse.ArgumentParser();ap.add_argument('command',choices=['launch','stop','release','status'])
    args,rest=ap.parse_known_args()
    result=launch(rest) if args.command=='launch' else stop() if args.command=='stop' else release() if args.command=='release' else status()
    print(json.dumps(result,ensure_ascii=False))

if __name__=='__main__':main()
