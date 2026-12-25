"""Real operator argument construction, leases, IPC and UDP; no motor imports."""
import ast,math,json,os,socket,sys,time,threading,types,importlib.util,subprocess
from pathlib import Path
import pytest
ROOT=Path(__file__).parents[1];sys.path.insert(0,str(ROOT/'scripts/hw'))
from ops_runtime import FixedCommandLease
from cmd_udp import CommandReceiver


def options():
    tree=ast.parse((ROOT/'tools/operator_settings.py').read_text());nodes=[]
    for n in tree.body:
        if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='DEFAULTS' for t in n.targets):nodes.append(n)
        if isinstance(n,ast.FunctionDef) and n.name=='runtime_options':nodes.append(n)
    ns={'math':math};exec(compile(ast.Module(body=nodes,type_ignores=[]),'<settings>','exec'),ns);return ns['runtime_options']


def test_selected_policy_filter_and_compensation_become_runtime_flags():
    args=options()({'policy':'/home/test/new/policy.onnx','back_enabled':False,'lpf_auto':False,'lpf_alpha':.42,'lean_back':2.5,'gyro_bias':.003,'path_imu':False})
    for flag,value in [('--onnx','/home/test/new/policy.onnx'),('--action-lpf-alpha','.42'),('--lean-back','2.5'),('--gyro-bias','.003'),('--path-yaw-clip','0')]:assert float(args[args.index(flag)+1])==float(value) if flag!='--onnx' else args[args.index(flag)+1]==value
    assert '--no-back-policy' in args and '--no-path-imu' in args and '--onnx-back' not in args
    ready=options()({},True);assert '--zero-action' in ready and '--no-back-policy' in ready


@pytest.mark.parametrize('d',[{'lpf_alpha':1.0},{'current':0},{'pgain':17000},{'gyro_bias':float('nan')}])
def test_invalid_runtime_tuning_is_rejected(d):
    with pytest.raises(ValueError):options()(d)


def test_fixed_lease_cannot_resume_after_expiry_or_link_loss():
    lease=FixedCommandLease();assert lease.begin([.05,0,0],10,True)
    assert lease.value(10.1,True)==(.05,0,0)
    assert lease.value(10.3,True)==(0,0,0);lease.pulse(10.31);assert lease.value(10.31,True)==(0,0,0)
    lease.begin([.05,0,0],11,True);assert lease.value(11.1,False)==(0,0,0)
    assert lease.value(11.11,True)==(0,0,0)
    with pytest.raises(ValueError):lease.begin([.2,0,0],12,True)


def test_fixed_gui_ipc_reaches_udp_and_expires_to_zero(tmp_path,monkeypatch):
    spec=importlib.util.spec_from_file_location('desktop_test',ROOT/'scripts/hw/desktop_pad.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    monkeypatch.setattr(m,'STATUS_PATH',tmp_path/'status.json');monkeypatch.setattr(m,'discover_pad',lambda mac:None)
    monkeypatch.setattr(m,'signal',types.SimpleNamespace(SIGINT=2,SIGTERM=15,signal=lambda *_:None))
    rx=CommandReceiver(port=0,bind='127.0.0.1',protocol='v2');rx.set_status(mode='READY',control_mode='policy')
    path=tmp_path/'operator.sock';args=types.SimpleNamespace(host='127.0.0.1',port=rx.port,hz=50,mac='00:00:00:00:00:00',log_root=tmp_path/'logs',seconds=1.3,axes=None,rt_axis=None,control_path=str(path))
    t=threading.Thread(target=m.run,args=(args,));t.start();ipc=socket.socket(socket.AF_UNIX,socket.SOCK_DGRAM)
    def wait_until(fn,timeout=.5):
        end=time.monotonic()+timeout
        while time.monotonic()<end:
            if fn():return
            time.sleep(.01)
        assert fn()
    def healthy():
        try:return json.loads((tmp_path/'status.json').read_text()).get('link_ok')
        except (OSError,ValueError):return False
    try:
        wait_until(healthy)
        ipc.sendto(json.dumps({'action':'fixed_begin','command':[.05,0,0]}).encode(),str(path))
        wait_until(lambda:rx.get()[0]==.05)
        ipc.sendto(b'{"action":"fixed_pulse"}',str(path));time.sleep(.04);assert rx.get()[0]==.05
        time.sleep(.32);wait_until(lambda:rx.get()==(0,0,0))
        ipc.sendto(b'{"action":"fixed_pulse"}',str(path));time.sleep(.05);assert rx.get()==(0,0,0)
        ipc.sendto(b'{"action":"estop"}',str(path));wait_until(lambda:rx.estopped)
    finally:
        t.join(timeout=2);ipc.close();rx.close()
    assert not t.is_alive()


def test_native_settings_and_fixed_buttons_do_not_execute_hardware():
    code=r'''
import sys,time
sys.path.insert(0,TOOLS)
from PyQt5 import QtWidgets
import duck_gui as g
state={'mode':'PAUSED','link_ok':True,'pad_connected':True,'command':[0,0,0],'receiver':{'status':{'mode':'READY','control_mode':'policy'}}}
g.read_status=lambda:state
calls=[];g.operator_request=lambda action,text='',**payload:calls.append((action,payload))
app=QtWidgets.QApplication([]);w=g.Window(offline=True);w.timer.stop();w.experiments.timer.stop()
w.settings.widgets['lpf_auto'].setChecked(False);w.settings.widgets['lpf_alpha'].setValue(.45)
w.settings.widgets['back_enabled'].setChecked(False)
args=w.robot_options();assert args[args.index('--action-lpf-alpha')+1]=='0.45' and '--no-back-policy' in args
assert '--seconds' not in args
w.experiments.preset.setCurrentText('전진');w.experiments.begin(True)
assert calls[-1]==('fixed_begin',{'command':[.05,0.,0.]})
w.experiments.stop('test');assert calls[-1][0]=='fixed_stop'
queued=[];w.submit=lambda name,fn:queued.append(name)
w.restart_robot();assert '재시작' in queued
w.release_robot();assert queued[-1]=='RE'
w.close();print('UI controls verified without SSH or motors')
'''.replace('TOOLS',repr(str(ROOT/'tools')))
    env=dict(os.environ,QT_QPA_PLATFORM='offscreen',PATH='/usr/bin:/bin')
    for k in ('PYTHONHOME','PYTHONPATH','LD_LIBRARY_PATH'):env.pop(k,None)
    r=subprocess.run(['/usr/bin/python3','-c',code],env=env,capture_output=True,text=True,timeout=20)
    assert r.returncode==0,r.stdout+r.stderr


def test_held_rt_recovers_automatically_through_real_udp_dropout(tmp_path,monkeypatch):
    """Exercise the actual relay loop and receiver through a lossy UDP proxy."""
    import select
    spec=importlib.util.spec_from_file_location('relay_recovery',ROOT/'scripts/hw/desktop_pad.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    dev=tmp_path/'js';dev.touch();state=tmp_path/'state.json'
    class Pad:
        stale=False;estopped=False;deadman_held=True
        def __init__(self,**kw):self.dev=kw['dev']
        def poll_pressed(self):return []
        def get(self):return (.05,0,0)
        def snapshot(self):return {'raw_command':[.05,0,0],'rt':32767}
        def close(self):pass
    monkeypatch.setattr(m,'STATUS_PATH',state);monkeypatch.setattr(m,'discover_pad',lambda _:str(dev))
    monkeypatch.setattr(m,'axis_layout',lambda _:((1,0,2),4));monkeypatch.setattr(m,'JoystickCommand',Pad)
    monkeypatch.setattr(m,'signal',types.SimpleNamespace(SIGINT=2,SIGTERM=15,signal=lambda *_:None))
    rx=CommandReceiver(port=0,bind='127.0.0.1',protocol='v2');rx.set_status(mode='READY',control_mode='policy')
    proxy=socket.socket(socket.AF_INET,socket.SOCK_DGRAM);proxy.bind(('127.0.0.1',0));target=('127.0.0.1',rx.port)
    drop=threading.Event();done=threading.Event()
    def forward():
        sender=None
        while not done.is_set():
            if not select.select([proxy],[],[],.02)[0]:continue
            data,addr=proxy.recvfrom(8192)
            if addr!=target:sender=addr
            if drop.is_set():continue
            if addr==target:
                if sender:proxy.sendto(data,sender)
            else:proxy.sendto(data,target)
    p=threading.Thread(target=forward);p.start()
    args=types.SimpleNamespace(host='127.0.0.1',port=proxy.getsockname()[1],hz=50,mac='fake',log_root=tmp_path/'logs',seconds=3,axes=None,rt_axis=None,control_path=str(tmp_path/'control.sock'))
    t=threading.Thread(target=m.run,args=(args,));t.start()
    def wait_for(fn):
        end=time.monotonic()+1
        while time.monotonic()<end:
            if fn():return
            time.sleep(.01)
        assert fn()
    try:
        wait_for(lambda:rx.get()[0]==.05)
        drop.set();wait_for(lambda:rx.stale);assert rx.get()==(0,0,0)
        drop.clear();wait_for(lambda:rx.get()[0]==.05)
        assert not rx.estopped  # no START, pause or reset input was supplied
    finally:
        t.join(4);done.set();p.join(1);proxy.close();rx.close()
    assert not t.is_alive()


@pytest.mark.parametrize('codes,expected,rt',[([0,1,2,5,9,10,16,17],(1,0,2),4),([0,1,2,3,4,5,16,17],(1,0,3),5)])
def test_actual_hid_codes_map_left_translation_and_right_rotation(tmp_path,monkeypatch,codes,expected,rt):
    spec=importlib.util.spec_from_file_location('axis_test',ROOT/'scripts/hw/desktop_pad.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    def ioctl(fd,op,arr,mutate):
        if op==0x80016A11:arr[0]=len(codes)
        else:
            for i,n in enumerate(codes):arr[i]=n
    monkeypatch.setattr(m.fcntl,'ioctl',ioctl)
    p=tmp_path/'device';p.touch()
    assert m.axis_layout(str(p))==(expected,rt)
