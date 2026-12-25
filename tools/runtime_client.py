"""Runtime status, monitor recovery and explicit user motor actions over SSH."""
import json,shlex,subprocess

class RuntimeClient:
    def __init__(self,host):
        self.ssh=['ssh','-o','BatchMode=yes','-o','ConnectTimeout=3','-o','ServerAliveInterval=3','-o','ServerAliveCountMax=2','parksuho@'+host]
    def remote(self,args,timeout=15):
        r=subprocess.run(self.ssh+[shlex.join(args)],capture_output=True,text=True,timeout=timeout)
        if r.returncode:raise RuntimeError((r.stderr or r.stdout).strip())
        return r.stdout.strip()
    def action(self,command,options=()):
        return json.loads(self.remote(['python3','/home/parksuho/duck_ops/runtime_service.py',command,*options],timeout=25))
    def policies(self):
        code="from pathlib import Path;import json;out=[];seen=set();\nfor pattern in ('v*/policy.onnx','policy*/policy.onnx','policies/*/*.onnx'):\n for p in Path.home().glob(pattern):\n  if str(p) in seen:continue\n  seen.add(str(p));m=p.parent/'policy.meta.json';out.append(dict(path=str(p),meta=json.loads(m.read_text()) if m.exists() else None))\nprint(json.dumps(sorted(out,key=lambda x:x['path'])))"
        return json.loads(self.remote(['python3','-c',code]))
