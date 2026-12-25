#!/usr/bin/env python3
"""Local command watchdog, sessions, ACKs and neutral-before-resume.

Existing callers use legacy 25-byte sim packets. Desktop operations explicitly
select protocol='v2'. Receiving commands never opens or arms hardware.
"""
from __future__ import annotations

import json
import math
import socket
import struct
import threading
import time

PACKET = '<IdfffB'
PACKET_SIZE = struct.calcsize(PACKET)
VX_RANGE = (-0.15, 0.15)
VY_RANGE = (-0.20, 0.20)
WZ_RANGE = (-1.0, 1.0)


def _clamp(v, lo, hi):
    return max(lo, min(hi, v))


class CommandReceiver:
    def __init__(self, port=9999, timeout=0.3, bind='0.0.0.0',
                 protocol='legacy', peer=None):
        if protocol not in ('legacy', 'v2') or not math.isfinite(timeout) or timeout <= 0:
            raise ValueError('invalid protocol or timeout')
        self.timeout, self.protocol, self.peer = timeout, protocol, peer
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        # Do not reuse this port: bench and controller must never share it.
        self._sock.bind((bind, port))
        self.port = self._sock.getsockname()[1]
        self._sock.settimeout(0.05)
        self._lock = threading.Lock()
        self._cmd = (0.0, 0.0, 0.0)
        self._last_rx = 0.0
        self._seq, self._n, self._dropped = 0, 0, 0
        self._session = None
        self._source = None
        self._neutral_required = True
        self._status = {'mode': 'link_only'}
        self._sent_ns = None
        self.estopped = False
        self._stop = False
        self._th = threading.Thread(target=self._loop, daemon=True, name='duck-command')
        self._th.start()

    def _decode(self, data):
        if self.protocol == 'legacy':
            if len(data) != PACKET_SIZE:
                raise ValueError('size')
            seq, sent, vx, vy, wz, stop = struct.unpack(PACKET, data)
            if not math.isfinite(sent) or stop not in (0, 1):
                raise ValueError('legacy fields')
            return {'seq': seq, 'cmd': [vx, vy, wz], 'estop': bool(stop),
                    'enabled': True, 'session': 'legacy', 'sent_ns': None}
        p = json.loads(data)
        if (not isinstance(p, dict) or p.get('v') != 2 or p.get('type') != 'command'
                or not isinstance(p.get('session'), str) or not 1 <= len(p['session']) <= 64
                or type(p.get('seq')) is not int or not 0 <= p['seq'] < 2 ** 32
                or type(p.get('enabled')) is not bool or type(p.get('estop')) is not bool
                or type(p.get('sent_ns')) is not int or p['sent_ns'] < 0):
            raise ValueError('schema')
        return p

    def _accept(self, p, addr, now):
        cmd = p.get('cmd')
        if (not isinstance(cmd, (list, tuple)) or len(cmd) != 3
                or any(type(v) not in (int, float) or not math.isfinite(v) for v in cmd)):
            raise ValueError('non-finite command')
        with self._lock:
            stale = not self._n or now - self._last_rx > self.timeout
            new_session = p['session'] != self._session or addr != self._source
            if self.protocol == 'v2':
                if new_session and (not stale or p['enabled']):
                    return False
                if stale or new_session:
                    self._neutral_required = True
            if not new_session and not (self.protocol == 'legacy' and stale):
                advance = (p['seq'] - self._seq) % (2 ** 32)
                if advance == 0 or advance >= 2 ** 31:
                    self._dropped += 1
                    return False
            self._session, self._source = p['session'], addr
            self._seq, self._last_rx = p['seq'], now
            self._sent_ns = p.get('sent_ns')
            self._n += 1
            if p['estop']:
                self.estopped = True
            if not p['enabled']:
                self._neutral_required = False
            enabled = p['enabled'] and not self.estopped
            if self.protocol == 'v2' and self._neutral_required:
                enabled = False
            self._cmd = tuple(_clamp(v, *r) for v, r in zip(cmd, (VX_RANGE, VY_RANGE, WZ_RANGE))) if enabled else (0.0, 0.0, 0.0)
            return True

    def _loop(self):
        while not self._stop:
            try:
                data, addr = self._sock.recvfrom(4096)
            except socket.timeout:
                continue
            except OSError:
                return
            if self.peer and addr[0] != self.peer:
                continue
            try:
                p = self._decode(data)
                accepted = self._accept(p, addr, time.monotonic())
                if self.protocol == 'v2' and accepted:
                    reply = dict(self.snapshot(), v=2, type='ack', echo_ns=p['sent_ns'])
                    self._sock.sendto(json.dumps(reply, allow_nan=False, separators=(',', ':')).encode(), addr)
            except (ValueError, KeyError, TypeError, UnicodeDecodeError, OverflowError):
                self._dropped += 1
            except OSError:
                if self._stop:
                    return

    def get(self):
        with self._lock:
            if not self._n or time.monotonic() - self._last_rx > self.timeout:
                if self.protocol == 'v2':
                    self._neutral_required = True
                return (0.0, 0.0, 0.0)
            return (0.0, 0.0, 0.0) if self.estopped else self._cmd

    @property
    def stale(self):
        with self._lock:
            return not self._n or time.monotonic() - self._last_rx > self.timeout

    def set_status(self, **values):
        with self._lock:
            self._status = dict(values)

    def snapshot(self):
        with self._lock:
            age = (time.monotonic() - self._last_rx) * 1000 if self._n else None
            stale = age is None or age > self.timeout * 1000
            return dict(session=self._session, seq=self._seq, packets=self._n,
                        rejected=self._dropped, age_ms=age, stale=stale,
                        estop=self.estopped, neutral_required=self._neutral_required or stale,
                        command=list((0.0, 0.0, 0.0) if stale or self.estopped else self._cmd),
                        source=list(self._source) if self._source else None,
                        status=dict(self._status))

    def stats(self):
        s = self.snapshot()
        age = s['age_ms'] if s['age_ms'] is not None else -1
        return f"packets {s['packets']} rejected {s['rejected']} age {age:.0f} ms" + (' ESTOP' if s['estop'] else '')

    def close(self):
        self._stop = True
        self._sock.close()
        self._th.join(timeout=0.5)


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser(description='Command link monitor; no hardware access')
    ap.add_argument('port', type=int, nargs='?', default=9999)
    ap.add_argument('--protocol', choices=('legacy', 'v2'), default='v2')
    ap.add_argument('--peer')
    ap.add_argument('--seconds', type=float, default=0)
    args = ap.parse_args()
    rx = CommandReceiver(port=args.port, protocol=args.protocol, peer=args.peer)
    end = time.monotonic() + args.seconds if args.seconds else float('inf')
    try:
        while time.monotonic() < end:
            print(json.dumps(rx.snapshot()), flush=True)
            time.sleep(0.5)
    except KeyboardInterrupt:
        pass
    finally:
        rx.close()
