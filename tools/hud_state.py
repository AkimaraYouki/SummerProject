"""Presentation of independent relay, transport, stop and robot states."""
import time


def describe(s,now_ns=None):
    now_ns=time.monotonic_ns() if now_ns is None else now_ns
    relay_age=max(0,(now_ns-s.get('mono_ns',now_ns))/1e6)
    relay_ok=relay_age<1000 and s.get('mode')!='RELAY_LOST'
    ack=s.get('receiver',{});last=s.get('last_ack_mono_ns')
    if last is None and ack.get('echo_ns') is not None and s.get('rtt_ms') is not None:
        last=int(ack['echo_ns']+s['rtt_ms']*1e6)
    ack_age=max(0,(now_ns-last)/1e6) if last else s.get('network',{}).get('ack_age_ms')
    source_ack_gap=max(0,(s.get('mono_ns',now_ns)-last)/1e6) if last else s.get('network',{}).get('ack_age_ms')
    transport=relay_ok and (ack_age<300 if ack_age is not None else bool(s.get('link_ok')))
    estop=bool(s.get('mode')=='ESTOP' or ack.get('estop'))
    robot=ack.get('status',{}).get('mode')
    net=s.get('network',{});p95=net.get('rtt_p95_ms');ratio=net.get('valid_ack_ratio')
    degraded=bool(transport and ((source_ack_gap is not None and source_ack_gap>=100) or
                                  (p95 is not None and p95>=100) or
                                  (ratio is not None and ratio<.95)))
    if not relay_ok:banner='PC 조종기 응답 없음 · 명령 전달 중지';tone='red'
    elif estop:
        banner='비상 홀드 잠김 · '+('Jetson 통신 정상' if transport else 'Jetson ACK 대기')+' · 재개 전 정지 잠금 해제 필요';tone='red'
    elif not transport:banner='통신 복구 중 · 이동 명령 0';tone='red'
    elif not s.get('pad_connected'):banner='패드 연결 대기 · 이동 명령 0';tone='amber'
    elif degraded:banner='통신 지연 증가 · 최근 ACK 지연과 확인율을 확인하세요';tone='amber'
    elif robot=='BENCH':banner='연결 감시 중 · 모터 토크 상태는 이 화면에서 미측정';tone='blue'
    elif s.get('mode')=='ACTIVE':banner='조종 중 · RT를 놓으면 이동 명령 0';tone='green'
    else:banner='통신 연결됨 · 정지 명령 / 조종 대기';tone='blue'
    return dict(relay_ok=relay_ok,relay_age_ms=relay_age,transport_ok=bool(transport),
                ack_age_ms=ack_age,source_ack_gap_ms=source_ack_gap,estop=estop,degraded=degraded,robot_mode=robot,banner=banner,tone=tone,
                link_label='연결 · 지연 높음' if degraded else '연결됨' if transport else 'ACK 대기' if relay_ok else '조종기 중단',
                control_label='비상 잠금' if estop else '감시 전용' if robot=='BENCH' else
                              {'ACTIVE':'정책 실행','READY':'정지 제어'}.get(robot,'상태 대기'))
