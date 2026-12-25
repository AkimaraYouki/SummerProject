"""Transport/dropout and logging contracts, with real UDP sockets and no hardware."""
import importlib.util
import json
import pathlib
import socket
import struct
import sys
import time

import pytest

HW = pathlib.Path(__file__).resolve().parents[1] / 'scripts' / 'hw'
sys.path.insert(0, str(HW))
from cmd_udp import CommandReceiver, PACKET
from ops_runtime import CommandTimeline, OperatorGate, SessionLog


def packet(seq, enabled=False, session='test', command=None, estop=False):
    return dict(v=2, type='command', session=session, seq=seq, sent_ns=time.monotonic_ns(),
                cmd=command or [0,0,0], enabled=enabled, estop=estop)


@pytest.fixture
def link():
    rx=CommandReceiver(port=0,bind='127.0.0.1',protocol='v2',timeout=.08)
    tx=socket.socket(socket.AF_INET,socket.SOCK_DGRAM);tx.settimeout(.2)
    def send(p, ack=True):
        tx.sendto(json.dumps(p).encode(),('127.0.0.1',rx.port))
        if ack:
            return json.loads(tx.recv(8192))
        time.sleep(.025)
    yield rx,send
    tx.close();rx.close()


def test_ack_echo_limits_and_duplicate_rejection(link):
    rx,send=link
    p=packet(1);a=send(p)
    assert a['echo_ns']==p['sent_ns'] and a['session']=='test'
    send(packet(2,True,command=[99,-99,99]))
    assert rx.get()==(.15,-.2,1)
    send(packet(2,True,command=[-.1,0,0]),False)
    assert rx.get()==(.15,-.2,1)
    send(packet(1,True,command=[-.1,0,0]),False)
    assert rx.get()==(.15,-.2,1)


def test_loss_zeros_and_requires_neutral_before_resuming(link):
    rx,send=link
    send(packet(1));send(packet(2,True,command=[.1,0,0]))
    time.sleep(.10)
    assert rx.get()==(0,0,0) and rx.stale
    send(packet(3,True,command=[.1,0,0]))
    assert rx.get()==(0,0,0)
    send(packet(4));send(packet(5,True,command=[.1,0,0]))
    assert rx.get()==(.1,0,0)


def test_new_session_cannot_take_over_live_source(link):
    rx,send=link
    send(packet(1));send(packet(2,True,command=[.1,0,0]))
    send(packet(1,session='other'),False)
    assert rx.snapshot()['session']=='test'
    time.sleep(.1)
    send(packet(2,session='other'))
    assert rx.snapshot()['session']=='other' and rx.get()==(0,0,0)


def test_estop_survives_new_commands_and_new_session(link):
    rx,send=link
    send(packet(1));send(packet(2,estop=True))
    send(packet(3,True,command=[.1,0,0]))
    assert rx.estopped and rx.get()==(0,0,0)
    time.sleep(.1);send(packet(1,session='restart'))
    assert rx.estopped


@pytest.mark.parametrize('cmd',[[float('nan'),0,0],[0,float('inf'),0],[True,0,0],[1,2]])
def test_bad_commands_do_not_refresh_watchdog(link,cmd):
    rx,send=link
    send(packet(1));before=rx.snapshot()['packets']
    p=packet(2);p['cmd']=cmd;send(p,False)
    assert rx.snapshot()['packets']==before


def test_first_packet_cannot_enable_motion(link):
    rx,send=link
    send(packet(1,True,command=[.1,0,0]),False)
    assert rx.get()==(0,0,0) and rx.snapshot()['packets']==0


def test_duplicate_port_owner_refused(link):
    rx,_=link
    with pytest.raises(OSError):
        other=CommandReceiver(port=rx.port,bind='127.0.0.1')
        other.close()


def test_sequence_wrap_and_legacy_compatibility(link):
    rx,send=link
    send(packet(2**32-1));send(packet(0,True,command=[.1,0,0]))
    assert rx.get()==(.1,0,0)
    legacy=CommandReceiver(port=0,bind='127.0.0.1',timeout=.1)
    tx=socket.socket(socket.AF_INET,socket.SOCK_DGRAM)
    try:
        tx.sendto(struct.pack(PACKET,1,time.time(),.1,0,0,0),('127.0.0.1',legacy.port))
        end=time.monotonic()+.2
        while legacy.stale and time.monotonic()<end:time.sleep(.005)
        assert legacy.get()[0]==pytest.approx(.1)
    finally:
        tx.close();legacy.close()


def test_rt_alone_controls_and_automatically_recovers_after_link_loss():
    g=OperatorGate()
    assert g.update(True,True,True,[])
    assert not g.update(True,True,False,[])
    assert not g.update(True,False,True,[])
    assert g.update(True,True,True,[])
    assert not g.update(False,True,True,[])
    assert g.update(True,True,True,[])
    assert g.update(True,True,True,['pause'])  # BACK no longer interrupts control
    assert not g.update(True,True,True,['estop'])
    assert not g.update(True,True,True,[])  # A is an explicit latched stop
    g.estopped=False
    assert g.update(True,True,True,[])


def test_session_flush_trace_replay_and_stale_gap(tmp_path):
    log=SessionLog(tmp_path,'test',{'joint_order':['joint']})
    log.record('control',command=[.1,0,0],obs=[1],action=[2],goal=[0],position=[0])
    log.record('event',event='marker')
    log.close()
    rows=[json.loads(s) for s in (log.path/'samples.jsonl').read_text().splitlines()]
    assert [r['kind'] for r in rows]==['control','event']
    assert json.loads((log.path/'summary.json').read_text())['writer_drained']
    trace=CommandTimeline(log.path)
    assert trace.at(0)==(.1,0,0) and trace.at(.31)==(0,0,0)
    f=tmp_path/'gap.jsonl'
    f.write_text('\n'.join(json.dumps(dict(kind='command',mono_ns=t,cmd=[.1,0,0],enabled=True)) for t in [0,1_000_000_000]))
    trace=CommandTimeline(f)
    assert trace.at(.5)==(0,0,0)


def test_actual_mode_gain_snapshot_uses_readback_bytes():
    import ast
    source=(HW/'rl_walk.py').read_text()
    tree=ast.parse(source)
    fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='deployment_registers')
    ns={'struct':struct,'NAMES':['left_knee','right_knee'],'IDS':[10,6]}
    exec(compile(ast.Module(body=[fn],type_ignores=[]),'<register snapshot>','exec'),ns)
    class IO:
        def sync_read_raw_data(self,ids,addr,length):
            assert ids==[10,6]
            values={11:b'\x05',80:struct.pack('<HHH',4700,0,1402),38:(1193).to_bytes(2,'little'),102:(700).to_bytes(2,'little')}
            return [values[addr]]*2
    class HWI:
        io=IO()
    got=ns['deployment_registers'](HWI())
    assert got['left_knee']['operating_mode']==5
    assert got['right_knee']['position_p']==1402
    assert got['left_knee']['goal_current_ticks']==700


def test_remote_estop_blocks_commands_without_losing_transport():
    from ops_runtime import command_link_health
    assert command_link_health(10.0,9.99,True)==(True,False)
    assert command_link_health(10.0,9.99,False)==(True,True)
    assert command_link_health(10.0,9.6,False)==(False,False)
    assert command_link_health(10.0,0,False)==(False,False)
    # ACK collector can run just after the main loop samples its clock.
    assert command_link_health(10.0,10.0001,False)==(True,True)
