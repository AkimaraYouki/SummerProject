from pathlib import Path
import importlib.util

P=Path(__file__).parents[1]/'tools/hud_state.py'
spec=importlib.util.spec_from_file_location('hud',P);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)


def state():
    return dict(mono_ns=10_000_000_000,last_ack_mono_ns=9_990_000_000,
                mode='PAUSED',link_ok=True,pad_connected=True,
                receiver={'status':{'mode':'BENCH'},'estop':False})


def test_estop_is_shown_independently_of_connected_transport():
    s=state();s['mode']='ESTOP';s['link_ok']=False;s['receiver']['estop']=True
    h=m.describe(s,10_000_000_000)
    assert h['transport_ok'] and h['estop'] and h['link_label']=='연결됨'
    assert '통신 정상' in h['banner'] and h['control_label']=='비상 잠금'


def test_old_ack_and_old_relay_are_not_presented_as_fresh():
    s=state();s['last_ack_mono_ns']=9_600_000_000
    assert not m.describe(s,10_000_000_000)['transport_ok']
    s=state();h=m.describe(s,11_100_000_000)
    assert not h['relay_ok'] and not h['transport_ok']


def test_bench_does_not_claim_torque_off():
    h=m.describe(state(),10_000_000_000)
    assert h['control_label']=='감시 전용'
    assert '토크' in h['banner'] and '미측정' in h['banner']


def test_high_delay_is_visible_without_relaxing_watchdog():
    s=state();s['network']={'rtt_p95_ms':180,'valid_ack_ratio':.8}
    h=m.describe(s,10_000_000_000)
    assert h['transport_ok'] and h['degraded'] and h['tone']=='amber'
    s['last_ack_mono_ns']=9_690_000_000
    assert not m.describe(s,10_000_000_000)['transport_ok']


def test_normal_ui_sample_age_does_not_falsely_warn_network_delay():
    s=state();h=m.describe(s,10_110_000_000)
    assert h['transport_ok'] and not h['degraded']
    assert h['source_ack_gap_ms']==10
