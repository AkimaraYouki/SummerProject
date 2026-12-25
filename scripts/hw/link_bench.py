#!/usr/bin/env python3
"""Jetson bench: command ACK + health log; never imports motor/IMU drivers."""
import argparse
import json
import os
import signal
import time
from cmd_udp import CommandReceiver
from ops_runtime import SessionLog


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--peer')
    ap.add_argument('--port', type=int, default=9999)
    ap.add_argument('--seconds', type=float, default=0)
    ap.add_argument('--log-root', default=os.path.expanduser('~/rl_logs/sessions'))
    args = ap.parse_args()
    rx = CommandReceiver(port=args.port, protocol='v2', peer=args.peer)
    log = SessionLog(args.log_root, 'bench', {'peer': args.peer, 'port': rx.port, 'hardware_opened': False})
    stop = False
    def done(*_):
        nonlocal stop
        stop = True
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, done)
    start, last_mode, printed = time.monotonic(), None, 0.0
    print(f'LINK BENCH, NO MOTORS: port {rx.port}; session {log.path}', flush=True)
    try:
        while not stop and (not args.seconds or time.monotonic() - start < args.seconds):
            s = rx.snapshot()
            mode = 'ESTOP' if s['estop'] else 'LINK_LOST' if s['stale'] else 'BENCH'
            rx.set_status(mode='BENCH', hardware_opened=False)
            log.record('link', **s)
            if mode != last_mode:
                log.record('event', event='mode', previous=last_mode, mode=mode)
                last_mode = mode
            if time.monotonic() - printed > 2:
                print(json.dumps(s), flush=True)
                printed = time.monotonic()
            time.sleep(0.02)
    finally:
        rx.close()
        log.record('event', event='bench_exit')
        log.close()


if __name__ == '__main__':
    main()
