#!/usr/bin/env python3
"""Session summaries and offline ONNX replay. No network or motor writes."""
import argparse
import json
import math
from pathlib import Path
import statistics


def load(path):
    p = Path(path).expanduser()
    f = p / 'samples.jsonl' if p.is_dir() else p
    return [json.loads(s) for s in f.read_text().splitlines() if s.strip()]


def percentile(v, p):
    return sorted(v)[min(len(v)-1, int((len(v)-1)*p))] if v else None


def analyse(path):
    rows = load(path)
    control = [r for r in rows if r.get('kind') == 'control']
    rtt = [r['rtt_ms'] for r in rows if r.get('rtt_ms') is not None]
    out = {'session': str(path), 'records': len(rows), 'control_samples': len(control),
           'rtt_ms': {'median': statistics.median(rtt) if rtt else None, 'p95': percentile(rtt, .95)},
           'events': [r for r in rows if r.get('kind') in ('event', 'marker')]}
    if control:
        times = [r.get('t_s', (r['mono_ns']-control[0]['mono_ns'])/1e9) for r in control]
        dt = [b-a for a,b in zip(times,times[1:])]
        errors = [[math.degrees(p-g) for p,g in zip(r['position'],r['goal'])] for r in control]
        out.update(duration_s=times[-1]-times[0], hz=1/statistics.mean(dt) if dt else None,
                   period_p99_ms=1000*percentile(dt,.99) if dt else None,
                   tracking_rms_deg=[math.sqrt(statistics.mean(e[i]**2 for e in errors)) for i in range(len(errors[0]))],
                   policy_back_samples=sum(bool(r.get('policy_back')) for r in control))
        p = Path(path)
        manifest = p/'manifest.json' if p.is_dir() else p.parent/'manifest.json'
        if manifest.exists():
            meta = json.loads(manifest.read_text())
            out['joint_order'] = meta.get('joint_order')
            out['policy'] = meta.get('policy', meta.get('checkpoint'))
    return out


def replay(path, policy):
    import numpy as np
    import onnxruntime as ort
    from ops_runtime import file_identity
    s = ort.InferenceSession(str(Path(policy).expanduser()), providers=['CPUExecutionProvider'])
    errs = []
    for r in load(path):
        if r.get('kind') != 'control' or 'obs' not in r:
            continue
        obs = np.asarray(r['obs'], dtype=np.float32).reshape(1,-1)
        actual = s.run(None,{s.get_inputs()[0].name:obs})[0].reshape(-1)
        expected = np.asarray(r['action'],dtype=np.float32)
        if actual.shape != expected.shape or not np.isfinite(actual).all():
            raise ValueError('action shape/nonfinite output')
        errs.append(float(np.max(np.abs(actual-expected))))
    if not errs:
        raise ValueError('no raw observations to replay')
    return {'samples':len(errs),'policy':file_identity(policy),
            'max_action_abs_error':max(errs),'median_action_abs_error':statistics.median(errs),
            'meaning':'same saved observation -> action check, not closed-loop hardware validation'}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('command',choices=('analyse','replay'))
    ap.add_argument('session')
    ap.add_argument('--vs',help='second sim/real session; compare with matched conditions')
    ap.add_argument('--policy')
    ap.add_argument('--out')
    args = ap.parse_args()
    if args.command == 'replay':
        if not args.policy:
            ap.error('replay requires --policy')
        result = replay(args.session,args.policy)
    else:
        result = analyse(args.session)
        if args.vs:
            result = {'first':result,'second':analyse(args.vs),
                      'note':'summary only; use matching command trace, policy and conditions; no clock-based automatic alignment'}
    text = json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False)
    if args.out:
        Path(args.out).write_text(text)
    print(text)


if __name__ == '__main__':
    main()
