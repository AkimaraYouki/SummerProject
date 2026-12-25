"""Controller service lifetime and RE contract, without opening any hardware."""
import importlib.util,sys,types
from pathlib import Path
import pytest
P=Path(__file__).parents[1]/'scripts/hw/runtime_service.py'

@pytest.fixture
def runtime(tmp_path,monkeypatch):
    spec=importlib.util.spec_from_file_location('runtime_test',P);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    monkeypatch.setattr(m.Path,'home',lambda:tmp_path)
    monkeypatch.setattr(m,'LOG',tmp_path/'rl_logs/runtime.log')
    monkeypatch.setattr(m,'serial_owners',lambda:[])
    return m

def test_explicit_launch_survives_ssh_and_has_no_time_limit(runtime,monkeypatch):
    m=runtime;calls=[]
    monkeypatch.setattr(m,'status',lambda:{'ActiveState':'inactive'})
    monkeypatch.setattr(m,'ctl',lambda *a,**kw:calls.append(a))
    monkeypatch.setattr(m.subprocess,'run',lambda a,**kw:(calls.append(a) or types.SimpleNamespace(returncode=0,stdout='',stderr='')))
    assert m.launch(['--onnx','/test/policy.onnx'])['active']
    args=calls[-1];assert args[0]=='systemd-run' and '--user' in args
    assert '--property=Restart=no' in args and args[args.index('--seconds')+1]=='0'
    assert args[-2:]==['--onnx','/test/policy.onnx']

def test_existing_unit_or_serial_owner_cannot_be_duplicated(runtime,monkeypatch):
    m=runtime;monkeypatch.setattr(m,'status',lambda:{'ActiveState':'active'})
    assert m.launch([])['already_running']
    monkeypatch.setattr(m,'status',lambda:{'ActiveState':'inactive'})
    monkeypatch.setattr(m,'serial_owners',lambda:[123])
    with pytest.raises(RuntimeError,match='123'):m.launch([])

def test_re_invokes_existing_estop_before_and_after_controller_stop(runtime,monkeypatch):
    m=runtime;events=[];(m.Path.home()/'estop.py').touch()
    monkeypatch.setattr(m.subprocess,'run',lambda args,**kw:events.append(('off',args[-1])))
    monkeypatch.setattr(m,'stop',lambda:events.append(('stop',None)))
    class FakeIO:
        def sync_read_torque_enable(self,ids):events.append(('read',len(ids)));return [0]*14
    monkeypatch.setitem(sys.modules,'rustypot',types.SimpleNamespace(Xl430PyController=lambda *a:FakeIO()))
    monkeypatch.setitem(sys.modules,'rustypot_hwi',types.SimpleNamespace(IDS=list(range(14)),BAUD=1000000))
    assert m.release()['torque_off']
    assert [e[0] for e in events]==['off','stop','off','read']
    assert list((m.Path.home()/'rl_logs/releases').glob('*.json'))


def test_brownout_exit_restores_monitor_and_reports_power_fault(runtime,monkeypatch):
    m=runtime;calls=[]
    m.LOG.parent.mkdir();m.LOG.write_text('[rl_walk] 정책 로드: /test/policy.onnx\n[rl_walk] !! 브라운아웃 정지: 전압 9.6 V\n[rl_walk] 종료\n')
    def ctl(*a,**kw):
        calls.append(a)
        return types.SimpleNamespace(stdout='ActiveState=inactive\nMainPID=0\n')
    monkeypatch.setattr(m,'ctl',ctl)
    s=m.status();assert s['stop_kind']=='brownout' and '9.6 V' in s['stop_reason']
    assert calls[-1]==('start','--no-block','duck-bench.service')
    assert m.exit_diagnosis(m.LOG.read_text()+'[rl_walk] 정책 로드: new\n정상 종료')['stop_kind']==''


def test_status_never_starts_monitor_over_an_existing_controller(runtime,monkeypatch):
    calls=[]
    monkeypatch.setattr(runtime,'ctl',lambda *a,**kw:(calls.append(a) or types.SimpleNamespace(stdout='ActiveState=active\n')))
    runtime.status();assert len(calls)==1
