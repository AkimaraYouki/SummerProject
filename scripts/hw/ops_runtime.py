"""Light operations support, inspired by perseverance's role separation.

No hardware imports. Control loops enqueue copies; a worker owns disk I/O.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import queue
import socket
import threading
import time
import uuid
import bisect
import math


def command_link_health(now, ack_at, remote_estop, timeout=0.3):
    """Transport can be healthy while a remote stop blocks all commands."""
    # The ACK thread may update ack_at just after the caller sampled now.
    transport_ok = bool(ack_at and max(0, now-ack_at) < timeout)
    return transport_ok, transport_ok and not remote_estop


class FixedCommandLease:
    """GUI test command; explicit begin plus 250 ms heartbeats, no auto resume."""
    def __init__(self, timeout=.25):
        self.timeout=timeout;self.armed=False;self.command=(0.,0.,0.);self.last=0.
    def begin(self, command, now, healthy):
        if (len(command)!=3 or any(type(x) not in (float,int) or not math.isfinite(x) for x in command)
                or any(not low<=x<=high for x,(low,high) in zip(command,[(-.15,.15),(-.2,.2),(-1.,1.)]))):
            raise ValueError('fixed command range/schema error')
        self.armed=bool(healthy);self.command=tuple(command);self.last=now
        return self.armed
    def pulse(self, now):
        if self.armed and now-self.last<=self.timeout:self.last=now
        else:self.stop()
    def value(self, now, healthy):
        if not healthy or now-self.last>self.timeout:self.stop()
        return self.command if self.armed else (0.,0.,0.)
    def stop(self):
        self.armed=False;self.command=(0.,0.,0.)


def file_identity(path):
    if not path:
        return None
    p = Path(path).expanduser().resolve()
    h = hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return {'path': str(p), 'sha256': h.hexdigest(), 'bytes': p.stat().st_size}


class SessionLog:
    """Bounded asynchronous JSONL writer; losses and failures stay observable."""

    def __init__(self, root, role, metadata=None, capacity=2048):
        self.id = time.strftime('%Y%m%d_%H%M%S') + '_' + uuid.uuid4().hex[:8]
        self.path = Path(root).expanduser() / (self.id + '_' + role)
        self.path.mkdir(parents=True, exist_ok=False)
        self.q = queue.Queue(maxsize=capacity)
        self.dropped = 0
        self.error = None
        self.closed = False
        self.started = time.monotonic_ns()
        self.meta = dict(metadata or {}, schema='duck.session.v1', session_id=self.id,
                         role=role, hostname=socket.gethostname(), pid=os.getpid(),
                         start_wall_ns=time.time_ns(), start_mono_ns=self.started,
                         boot_id=self._boot_id())
        (self.path / 'manifest.json').write_text(json.dumps(self.meta, indent=2, ensure_ascii=False))
        self.thread = threading.Thread(target=self._writer, daemon=True, name='duck-log')
        self.thread.start()

    @staticmethod
    def _boot_id():
        try:
            return Path('/proc/sys/kernel/random/boot_id').read_text().strip()
        except OSError:
            return None

    def record(self, kind, **values):
        if self.closed:
            return
        row = dict(values, kind=kind, mono_ns=time.monotonic_ns(), wall_ns=time.time_ns())
        try:
            self.q.put_nowait(row)
        except queue.Full:
            self.dropped += 1

    def _writer(self):
        try:
            with (self.path / 'samples.jsonl').open('w', buffering=65536) as f:
                flushed = time.monotonic()
                while True:
                    try:
                        item = self.q.get(timeout=0.2)
                    except queue.Empty:
                        f.flush()
                        continue
                    if item is None:
                        break
                    f.write(json.dumps(item, allow_nan=False, separators=(',', ':')) + '\n')
                    if time.monotonic() - flushed > 0.5:
                        f.flush()
                        flushed = time.monotonic()
        except Exception as exc:
            self.error = f'{type(exc).__name__}: {exc}'

    def close(self):
        if self.closed:
            return
        self.closed = True
        while self.thread.is_alive():
            try:
                self.q.put(None, timeout=0.1)
                break
            except queue.Full:
                continue
        self.thread.join(timeout=5)
        final = {'dropped_records': self.dropped, 'writer_error': self.error,
                 'writer_drained': not self.thread.is_alive(), 'end_wall_ns': time.time_ns(),
                 'duration_s': (time.monotonic_ns() - self.started) / 1e9}
        (self.path / 'summary.json').write_text(json.dumps(final, indent=2))


class OperatorGate:
    """RT is the sole movement deadman; transport recovery is automatic."""

    def __init__(self):
        self.armed = False
        self.estopped = False

    def update(self, connected, link_ok, deadman, edges):
        if 'estop' in edges:
            self.estopped = True
        self.armed = bool(connected and link_ok and not self.estopped)
        return self.armed and deadman and not self.estopped


class CommandTimeline:
    """Replay operator/control samples on simulation time; zero beyond trace end."""

    def __init__(self, path):
        p = Path(path).expanduser()
        if p.is_dir():
            p = p / 'samples.jsonl'
        rows = []
        with p.open() as f:
            for line in f:
                r = json.loads(line)
                if r.get('kind') not in ('command', 'control'):
                    continue
                cmd = r.get('command', r.get('cmd'))
                if (not isinstance(cmd, list) or len(cmd) != 3
                        or any(not isinstance(v, (float, int)) or not math.isfinite(v) for v in cmd)):
                    raise ValueError('invalid command trace')
                if r.get('enabled') is False or r.get('estop'):
                    cmd = [0, 0, 0]
                rows.append((r['mono_ns'], tuple(cmd)))
        if not rows:
            raise ValueError('no command/control samples')
        if any(b[0] < a[0] for a, b in zip(rows, rows[1:])):
            raise ValueError('non-monotonic command trace')
        first = rows[0][0]
        self.times = [(r[0] - first) / 1e9 for r in rows]
        self.commands = [r[1] for r in rows]
        self.duration = self.times[-1]

    def at(self, elapsed):
        i = bisect.bisect_right(self.times, elapsed) - 1
        if i < 0 or elapsed > self.times[-1] + 0.3 or elapsed - self.times[i] > 0.3:
            return (0.0, 0.0, 0.0)
        return self.commands[i]
