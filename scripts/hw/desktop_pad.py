#!/usr/bin/env python3
"""Desktop Xbox operator. No Isaac/ROS/hardware dependency; Jetson owns control.

RT: deadman. A: latched hold request. X: experiment marker.
Lost pad/ACK: zero command; reconnect automatically restores RT control.
"""
from __future__ import annotations

import argparse
import array
from collections import deque
import fcntl
import json
import os
from pathlib import Path
import signal
import select
import socket
import subprocess
import threading
import time

from joy_local import JoystickCommand, default_buttons
from ops_runtime import OperatorGate, SessionLog, command_link_health, FixedCommandLease

STATUS_PATH = Path(f'/tmp/duck-desktop-status-{os.getuid()}.json')


def discover_pad(mac):
    for p in sorted(Path('/sys/class/input').glob('js*')):
        try:
            uniq = (p / 'device/uniq').read_text().strip().lower()
            if uniq == mac.lower():
                return '/dev/input/' + p.name
        except OSError:
            continue
    return None


def axis_layout(dev):
    """Use Linux ABS codes, not joydev indices which change with driver/host."""
    fd = os.open(dev, os.O_RDONLY | os.O_NONBLOCK)
    try:
        count = array.array('B', [0])
        fcntl.ioctl(fd, 0x80016A11, count, True)
        codes = array.array('B', [0] * 64)
        fcntl.ioctl(fd, 0x80406A32, codes, True)
        axes = list(codes[:count[0]])
        # BT Microsoft: X,Y,Z,RZ,GAS,BRAKE = LX,LY,RX,RY,RT,LT.
        # USB xpad: X,Y,Z,RX,RY,RZ = LX,LY,LT,RX,RY,RT.
        if 9 in axes and 10 in axes:
            return (axes.index(1), axes.index(0), axes.index(2)), axes.index(9)
        if all(k in axes for k in (0, 1, 3, 5)):
            return (axes.index(1), axes.index(0), axes.index(3)), axes.index(5)
        raise ValueError(f'Unknown axis map {axes}; supply --axes and --rt-axis')
    finally:
        os.close(fd)


def reconnect_worker(mac, stop):
    while not stop.wait(5):
        if discover_pad(mac):
            continue
        try:
            subprocess.run(['bluetoothctl', 'connect', mac], capture_output=True, timeout=3)
        except (OSError, subprocess.TimeoutExpired):
            pass


def run(args):
    if not 1 <= args.hz <= 100:
        raise SystemExit('--hz must be in 1..100')
    target = (socket.gethostbyname(args.host), args.port)
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.setblocking(False)
    log = SessionLog(args.log_root, 'desktop', {'target': target, 'controller_mac': args.mac,
                                              'transport': 'duck.command.v2', 'hz': args.hz})
    gate = OperatorGate()
    fixed = FixedCommandLease()
    stop = threading.Event()
    control_path = getattr(args,'control_path',None) or f'/tmp/duck-operator-{os.getuid()}.sock'
    control = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
    try:
        os.unlink(control_path)
    except FileNotFoundError:
        pass
    control.bind(control_path)
    os.chmod(control_path, 0o600)
    control.setblocking(False)
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.set())
    worker = threading.Thread(target=reconnect_worker, args=(args.mac, stop), daemon=True)
    worker.start()
    joy = None
    seq = 0
    ack, ack_at, rtt_ms = {}, 0.0, None
    sent_times = {}
    recent_sent = deque(maxlen=512)
    recent_acks = deque(maxlen=512)
    ack_lock = threading.Lock()
    link_state = {'ack': {}, 'seq': -1, 'at': 0.0, 'rtt_ms': None}

    def collect_acks():
        while not stop.is_set():
            try:
                ready, _, _ = select.select([sock], [], [], 0.05)
                if not ready:
                    continue
                data, source = sock.recvfrom(8192)
                received_ns = time.monotonic_ns()
                if source != target:
                    continue
                reply = json.loads(data)
                n = reply.get('seq')
                with ack_lock:
                    if (reply.get('v') != 2 or reply.get('type') != 'ack'
                            or reply.get('session') != log.id or type(n) is not int
                            or n <= link_state['seq'] or n not in sent_times
                            or reply.get('echo_ns') != sent_times[n]):
                        continue
                    measured = (received_ns - sent_times[n]) / 1e6
                    if measured > 300:
                        continue
                    link_state.update(ack=reply, seq=n, at=received_ns / 1e9, rtt_ms=measured)
                    recent_acks.append((received_ns / 1e9, n, measured))
                    for k in list(sent_times):
                        if k <= n:
                            del sent_times[k]
            except (OSError, ValueError, AttributeError, TypeError):
                continue

    ack_thread = threading.Thread(target=collect_acks, daemon=True, name='duck-ack')
    ack_thread.start()
    start = next_tick = time.monotonic()
    next_probe = next_status = next_print = 0.0
    prev_mode = None
    print(f'Xbox -> {target[0]}:{target[1]} | RT + sticks; A hold; X marker')
    print(f'Session: {log.path}', flush=True)
    try:
        while not stop.is_set() and (not args.seconds or time.monotonic() - start < args.seconds):
            now = time.monotonic()
            if now >= next_probe:
                dev = discover_pad(args.mac)
                if joy is not None and (dev != joy.dev or not os.path.exists(joy.dev)):
                    joy.close()
                    joy = None
                if joy is None and dev:
                    try:
                        axes, rt = axis_layout(dev) if args.axes is None else (tuple(args.axes), args.rt_axis)
                        joy = JoystickCommand(dev=dev, axes=axes, deadman_axis=rt)
                        log.record('event', event='pad_connected', device=dev, axes=axes, rt_axis=rt)
                    except (OSError, ValueError) as exc:
                        log.record('event', event='pad_error', detail=str(exc))
                next_probe = now + 1
            with ack_lock:
                ack, ack_at, rtt_ms = dict(link_state['ack']), link_state['at'], link_state['rtt_ms']
            connected = joy is not None and not joy.stale
            link_ok, command_ready = command_link_health(now, ack_at, ack.get('estop'))
            # Complete the receiver's automatic neutral handshake after a gap.
            command_ready = command_ready and not ack.get('neutral_required',False)
            edges = joy.poll_pressed() if joy else []
            while True:
                try:
                    request = json.loads(control.recv(2048))
                    action = request.get('action')
                    if action in ('pause', 'estop'):
                        edges.append(action)
                        fixed.stop()
                    elif action == 'arm':edges.append('start')
                    elif action == 'reset':
                        if joy is None or joy.reset_estop():gate.estopped=False
                        fixed.stop()
                    elif action == 'fixed_begin':
                        gate.armed=False
                        try:
                            active=ack.get('status',{}).get('mode') in ('ACTIVE','READY')
                            fixed.begin(request.get('command',[]),now,command_ready and active and not gate.estopped)
                            log.record('event',event='fixed_begin',command=list(fixed.command),accepted=fixed.armed)
                        except ValueError as exc:log.record('event',event='fixed_rejected',detail=str(exc))
                    elif action == 'fixed_pulse':fixed.pulse(now)
                    elif action == 'fixed_stop':fixed.stop();gate.armed=False
                    elif action == 'marker':
                        log.record('marker', text=str(request.get('text', 'UI marker'))[:200])
                except BlockingIOError:
                    break
                except (ValueError, AttributeError, OSError):
                    break
            if joy and joy.estopped and 'estop' not in edges:
                edges.append('estop')
            held = bool(joy and joy.deadman_held)
            if fixed.armed:
                gate.armed=False
                edges=[edge for edge in edges if edge!='start']
            enabled = gate.update(connected, command_ready, held, edges)
            fixed_command=fixed.value(now,command_ready and not gate.estopped)
            source='fixed' if fixed.armed else 'pad'
            if fixed.armed:enabled=True;command=fixed_command
            else:command = joy.get() if enabled else (0.0, 0.0, 0.0)
            mode = ('ESTOP' if gate.estopped or ack.get('estop') else
                    'PAD_LOST' if not connected and not fixed.armed else 'LINK_LOST' if not link_ok else
                    'ACTIVE' if enabled else 'READY' if gate.armed else 'PAUSED')
            if mode != prev_mode:
                log.record('event', event='mode', previous=prev_mode, mode=mode)
                prev_mode = mode
            if 'btn3' in edges:  # default_buttons maps only operational buttons; HID X=3.
                log.record('marker', text='operator X')
            seq = (seq + 1) % (2 ** 32)
            sent_ns = time.monotonic_ns()
            packet = dict(v=2, type='command', session=log.id, seq=seq, sent_ns=sent_ns,
                          cmd=list(command), enabled=enabled, estop=gate.estopped)
            try:
                with ack_lock:
                    sent_times[seq] = sent_ns
                    recent_sent.append((sent_ns / 1e9, seq))
                    if len(sent_times) > 100:
                        del sent_times[next(iter(sent_times))]
                sock.sendto(json.dumps(packet, allow_nan=False).encode(), target)
            except OSError as exc:
                gate.armed = False
                log.record('event', event='send_error', detail=str(exc))
            log.record('command', **packet, mode=mode, pad_connected=connected,
                       ack_age_ms=max(0, (time.monotonic() - ack_at) * 1000) if ack_at else None, rtt_ms=rtt_ms,
                       receiver=ack, buttons=edges)
            if now >= next_status:
                with ack_lock:
                    sent_recent = [(t,n) for t,n in recent_sent if t >= now-3]
                    acks_recent = [(t,n,r) for t,n,r in recent_acks if t >= now-3]
                settled = {n for t,n in sent_recent if t <= now-0.3}
                answered = {n for _,n,_ in acks_recent}
                rtts = sorted(r for _,_,r in acks_recent)
                window = max(.1,min(3,now-start))
                network = dict(ack_age_ms=max(0,(now-ack_at)*1000) if ack_at else None,
                               tx_hz=len(sent_recent)/window, ack_hz=len(acks_recent)/window,
                               valid_ack_ratio=len(settled & answered)/len(settled) if settled else None,
                               rtt_p95_ms=rtts[min(len(rtts)-1,int(.95*(len(rtts)-1)))] if rtts else None)
                status = dict(schema='duck.status.v1', mono_ns=time.monotonic_ns(),
                              mode=mode, pad_connected=connected, link_ok=link_ok,
                              command_ready=command_ready, rt_held=held,
                              command_source=source,operator_armed=gate.armed,fixed_active=fixed.armed,
                              pad=joy.snapshot() if joy else {},
                              last_ack_mono_ns=int(ack_at*1e9) if ack_at else None, network=network,
                              command=list(command), rtt_ms=rtt_ms, receiver=ack,
                              session=str(log.path), dropped_logs=log.dropped, log_error=log.error)
                tmp = STATUS_PATH.with_suffix('.tmp')
                tmp.write_text(json.dumps(status, allow_nan=False))
                tmp.replace(STATUS_PATH)
                next_status = now + 0.1
            if now >= next_print:
                print(f'{mode:10} pad={connected} link={link_ok} rtt={rtt_ms!s:>8}ms cmd={command}', flush=True)
                next_print = now + 2
            next_tick += 1 / args.hz
            stop.wait(max(0, next_tick - time.monotonic()))
            if time.monotonic() - next_tick > 1 / args.hz:
                next_tick = time.monotonic()
    finally:
        # Best effort immediate zero. The Jetson watchdog also zeros on timeout.
        for i in range(3):
            seq = (seq + 1) % (2 ** 32)
            packet = dict(v=2, type='command', session=log.id, seq=seq,
                          sent_ns=time.monotonic_ns(), cmd=[0, 0, 0], enabled=False,
                          estop=gate.estopped)
            try:
                sock.sendto(json.dumps(packet).encode(), target)
            except OSError:
                pass
        stop.set()
        if joy:
            joy.close()
        ack_thread.join(timeout=0.2)
        sock.close()
        control.close()
        try:
            os.unlink(control_path)
        except FileNotFoundError:
            pass
        log.record('event', event='operator_exit')
        log.close()


def main():
    lock = open(f'/tmp/duck-desktop-{os.getuid()}.lock', 'w')
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit('Desktop relay already running; use scripts/duck status.')
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--host', default='10.126.36.221')
    ap.add_argument('--port', type=int, default=9999)
    ap.add_argument('--mac', default='C0:D6:D5:D4:83:76')
    ap.add_argument('--hz', type=float, default=50)
    ap.add_argument('--axes', type=int, nargs=3, metavar=('VX', 'VY', 'WZ'))
    ap.add_argument('--rt-axis', type=int)
    ap.add_argument('--seconds', type=float, default=0)
    ap.add_argument('--log-root', default=os.path.expanduser('~/odm_out/sessions'))
    ap.add_argument('--control-path',help=argparse.SUPPRESS)
    args = ap.parse_args()
    if (args.axes is None) != (args.rt_axis is None):
        ap.error('--axes and --rt-axis must be given together')
    run(args)


if __name__ == '__main__':
    main()
