"""Operator-triggered fixed commands and declared manual ground truth."""
import json,math,time
from pathlib import Path
from datetime import datetime
from PyQt5 import QtCore,QtWidgets as W
from hud_state import describe

PRESETS={'정지':(0,0,0),'전진':(.05,0,0),'후진':(-.05,0,0),'왼 게걸음':(0,.05,0),'오른 게걸음':(0,-.05,0),'왼 회전':(0,0,.25),'오른 회전':(0,0,-.25)}

class ExperimentPanel(W.QWidget):
    def __init__(self,send,settings):
        super().__init__();self.send=send;self.settings=settings;self.status={};self.running=False;self.samples=[];self.last_run=None;self.deadline=None;self.started=0
        outer=W.QVBoxLayout(self);scroll=W.QScrollArea();scroll.setWidgetResizable(True);body=W.QWidget();v=W.QVBoxLayout(body)
        self.block_reason=W.QLabel();self.block_reason.setWordWrap(True);v.addWidget(self.block_reason)
        g=W.QGroupBox('패드 입력 → 명령 게이트 → Jetson');f=W.QGridLayout(g);self.pad_values=[]
        for i,label in enumerate(['패드 전후 입력','패드 좌우 입력','패드 회전 입력']):
            value=W.QLabel('—');f.addWidget(W.QLabel(label),0,i);f.addWidget(value,1,i);self.pad_values.append(value)
        self.pad_info=W.QLabel();self.pad_info.setWordWrap(True);f.addWidget(self.pad_info,2,0,1,3);v.addWidget(g)
        g=W.QGroupBox('고정 명령 시험 · GUI 250 ms 데드맨');f=W.QGridLayout(g)
        self.preset=W.QComboBox();self.preset.addItems(PRESETS);self.preset.currentTextChanged.connect(self.preset_changed);f.addWidget(self.preset,0,0,1,2)
        self.command=[]
        for i,(label,limit) in enumerate([('전후 vx (m/s)',.15),('좌우 vy (m/s)',.2),('회전 wz (rad/s)',1)]):
            w=W.QDoubleSpinBox();w.setRange(-limit,limit);w.setDecimals(3);w.setSingleStep(.01 if i<2 else .05);self.command.append(w);f.addWidget(W.QLabel(label),1,i);f.addWidget(w,2,i)
        self.duration=W.QDoubleSpinBox();self.duration.setRange(.2,30);self.duration.setValue(5);self.duration.setSuffix(' 초');f.addWidget(self.duration,3,0)
        self.timed=W.QPushButton('고정 명령 시간 시험');self.timed.clicked.connect(lambda:self.begin(True));f.addWidget(self.timed,3,1)
        self.held=W.QPushButton('누르는 동안 실행');self.held.pressed.connect(lambda:self.begin(False));self.held.released.connect(self.stop);f.addWidget(self.held,3,2)
        stop=W.QPushButton('명령 0 · 시험 중지');stop.clicked.connect(lambda:self.stop('사용자 중지'));f.addWidget(stop,4,0,1,3)
        self.progress=W.QProgressBar();self.progress.setRange(0,100);f.addWidget(self.progress,5,0,1,3)
        note=W.QLabel('실기 정책 실행 후 사용합니다. 고정 시험은 패드 RT 대신 이 GUI의 100 ms heartbeat로 명령을 유지합니다. 창 비활성화·heartbeat 만료·통신 끊김·A/홀드 정지 시 중단하며 자동 재개하지 않습니다.');note.setWordWrap(True);f.addWidget(note,6,0,1,3);v.addWidget(g)
        g=W.QGroupBox('실행 중 실제 적용값 · 관측');f=W.QGridLayout(g);self.live=W.QLabel('정책 실행 대기');self.live.setWordWrap(True);f.addWidget(self.live,0,0,1,3);self.metrics=W.QLabel();self.metrics.setWordWrap(True);f.addWidget(self.metrics,1,0,1,3);v.addWidget(g)
        g=W.QGroupBox('바닥 시험의 수동 실측 · 결과 저장');f=W.QFormLayout(g);self.observed={}
        for key,label,lo,hi in [('forward_m','실측 전후 이동 (m)',-20,20),('lateral_m','실측 횡이동 (m)',-20,20),('heading_deg','실측 방위 변화 (°)',-360,360)]:
            w=W.QDoubleSpinBox();w.setRange(lo,hi);w.setDecimals(3);w.setSingleStep(.01 if key!='heading_deg' else 1);self.observed[key]=w;f.addRow(label,w)
        self.measured=W.QCheckBox('직접 측정한 값을 입력했습니다');f.addRow(self.measured)
        self.note=W.QLineEdit();self.note.setPlaceholderText('바닥·배터리·지지 여부·줄자로 잰 거리 등');f.addRow('조건 / 측정 방법',self.note)
        b=W.QPushButton('실험 결과 JSON 저장');b.clicked.connect(self.save);f.addRow(b);self.result=W.QLabel();self.result.setWordWrap(True);f.addRow(self.result);v.addWidget(g)
        self.report=W.QPlainTextEdit();self.report.setReadOnly(True);self.report.setMaximumHeight(160);v.addWidget(self.report);v.addStretch();scroll.setWidget(body);outer.addWidget(scroll)
        self.timer=QtCore.QTimer(self);self.timer.timeout.connect(self.tick);self.timer.start(100)
    def preset_changed(self,name):
        for w,x in zip(self.command,PRESETS[name]):w.setValue(x)
    def allowed(self):
        h=describe(self.status);st=self.status.get('receiver',{}).get('status',{})
        return h['transport_ok'] and not h['estop'] and h['robot_mode'] in ('ACTIVE','READY') and st.get('control_mode')!='ready'
    def begin(self,timed):
        if not self.allowed():return
        cmd=[w.value() for w in self.command]
        try:self.send('fixed_begin',command=cmd)
        except OSError as e:self.result.setText(str(e));return
        self.started=time.monotonic();self.deadline=self.started+self.duration.value() if timed else None;self.samples=[];self.running=True
        self.last_run=dict(requested_command=cmd,requested_duration_s=self.duration.value() if timed else None,settings=self.settings(),started_wall=datetime.now().astimezone().isoformat(),desktop_session=self.status.get('session'),source='GUI fixed lease',manual_measurement=None)
        self.result.setText('고정 명령 실행 중 · 명령 0 버튼 또는 A/홀드로 중단')
    def stop(self,reason='시험 종료'):
        if not self.running:return
        self.running=False
        try:self.send('fixed_stop')
        except OSError:pass
        if self.last_run:self.last_run.update(elapsed_s=time.monotonic()-self.started,stop_reason=str(reason),telemetry_samples=len(self.samples))
        self.result.setText('고정 명령 종료 · '+str(reason));self.progress.setValue(100)
    def tick(self):
        if not self.running:return
        if not self.allowed():self.stop('통신/정지 게이트');return
        if self.deadline and time.monotonic()>=self.deadline:self.stop('설정 시간 완료');return
        if time.monotonic()-self.started>.5 and not self.status.get('fixed_active'):
            self.stop('명령 lease 중단 · 버튼을 다시 눌러 시작');return
        try:self.send('fixed_pulse')
        except OSError as e:self.stop(str(e));return
        if self.deadline:self.progress.setValue(int(100*(time.monotonic()-self.started)/(self.deadline-self.started)))
    def update_status(self,s):
        self.status=s;h=describe(s);st=s.get('receiver',{}).get('status',{})
        if h['estop']:reason='현재 이동 차단: 비상 잠금. 적용 / 재시작 후 RT+스틱.'
        elif h['robot_mode']=='BENCH':reason='현재 이동 차단: 실기 제어가 꺼져 있고 연결만 감시 중입니다. 실행을 누르세요.'
        elif not h['transport_ok']:reason='현재 이동 차단: Jetson ACK를 기다립니다.'
        elif st.get('control_mode')=='ready':reason='READY 유지 중(액션 0)입니다. 걷기 시험은 선택 정책으로 적용 / 재시작하세요.'
        elif not s.get('operator_armed') and s.get('command_source')!='fixed':reason='RT+스틱으로 조종합니다.'
        else:reason='명령 경로 준비 · 패드 RT 또는 GUI 고정 명령 시험을 사용할 수 있습니다.'
        self.block_reason.setText(reason);self.timed.setEnabled(self.allowed() and not self.running);self.held.setEnabled(self.allowed())
        for w,x in zip(self.pad_values,s.get('pad',{}).get('raw_command',[0,0,0])):w.setText(f'{x:+.3f}')
        self.pad_info.setText(f"RT {'눌림' if s.get('rt_held') else '놓임'} · 명령원 {s.get('command_source','pad')} · 눌린 버튼 {s.get('pad',{}).get('buttons_down',[])}")
        pid=st.get('applied_pid');self.live.setText(f"적용 정책 {st.get('policy_name','—')} · LPF α {st.get('applied_lpf','—')} · P/D/전류 tick {pid or '—'}")
        pos=st.get('position',[]);goal=st.get('goal',[]);mask=st.get('measured_joint_mask',[False]*14)
        errors=[p-g for p,g,m in zip(pos,goal,mask) if m];rms=math.sqrt(sum(x*x for x in errors)/len(errors)) if errors else None
        self.metrics.setText(f"관절 RMS {math.degrees(rms):.3f}° ({rms:.5f} rad)" if rms is not None else '관절 실측 대기')
        self.metrics.setText(self.metrics.text()+f" · 방위 오차 {st.get('yaw_error_deg','—')}° · 전압 {st.get('voltage_min','—')} V · loop {st.get('loop_ms',0):.1f} ms")
        if self.running:
            stamp=s.get('receiver',{}).get('echo_ns')
            if stamp and (not self.samples or stamp!=self.samples[-1]['echo_ns']):self.samples.append(dict(echo_ns=stamp,command=s.get('receiver',{}).get('command',[0,0,0]),rms_rad=rms,yaw_error_deg=st.get('yaw_error_deg'),voltage_min=st.get('voltage_min'),loop_ms=st.get('loop_ms')))
    def save(self):
        if not self.last_run:self.result.setText('고정 명령 시험을 먼저 실행하세요.');return
        d=dict(self.last_run);integral=[0.,0.,0.];gaps=0
        for a,b in zip(self.samples,self.samples[1:]):
            dt=(b['echo_ns']-a['echo_ns'])/1e9
            if not 0<=dt<=.3:gaps+=1;continue
            for i,x in enumerate(a['command']):integral[i]+=x*dt
        d.update(ack_command_integral=dict(forward_m=integral[0],lateral_m=integral[1],heading_rad=integral[2]),ack_integral_excluded_gaps=gaps,conditions=self.note.text(),samples=self.samples,interpretation='ACK로 확인한 명령의 적분이며 측정 이동거리가 아님. 실측은 사용자 입력일 때만 계산.')
        if self.measured.isChecked():
            measured={k:w.value() for k,w in self.observed.items()};d['manual_measurement']=measured
            d['command_minus_measured']=dict(forward_m=integral[0]-measured['forward_m'],lateral_m=integral[1]-measured['lateral_m'],heading_deg=math.degrees(integral[2])-measured['heading_deg'])
        p=Path.home()/'odm_out/experiments'/datetime.now().strftime('%Y%m%d_%H%M%S.json');p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(d,ensure_ascii=False,indent=2,allow_nan=False));self.result.setText('저장: '+str(p));self.report.setPlainText(json.dumps({k:v for k,v in d.items() if k!='samples'},ensure_ascii=False,indent=2))
