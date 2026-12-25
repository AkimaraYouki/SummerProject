#!/usr/bin/env python3
"""OpenDuck operations HUD. Opening the HUD never starts motors."""
from __future__ import annotations
import concurrent.futures,json,math,os,shlex,socket,subprocess,sys,time
from collections import deque
from pathlib import Path
from PyQt5 import QtCore,QtGui,QtWidgets as W
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'tools'))
from hud_state import describe
from operator_settings import SettingsPanel,runtime_options
from experiment_panel import ExperimentPanel
from joint_view import JointPanel
from runtime_client import RuntimeClient
from training_dialog import TrainingDialog
HUD_BUILD='2026.11.28-r4.1'
STATE=Path(f'/tmp/duck-desktop-status-{os.getuid()}.json')
TB='http://127.0.0.1:6006/'

def operator_request(action,text='',**payload):
    s=socket.socket(socket.AF_UNIX,socket.SOCK_DGRAM)
    try:s.sendto(json.dumps(dict(action=action,text=text,**payload)).encode(),f'/tmp/duck-operator-{os.getuid()}.sock')
    finally:s.close()

def read_status():
    try:
        s=json.loads(STATE.read_text())
        if time.monotonic_ns()-s['mono_ns']>1_000_000_000:s.update(mode='RELAY_LOST',link_ok=False,pad_connected=False,command=[0,0,0])
        return s
    except (OSError,ValueError,KeyError):return dict(mode='RELAY_LOST',link_ok=False,pad_connected=False,command=[0,0,0])

class Signals(QtCore.QObject):done=QtCore.pyqtSignal(str,object)

class History(W.QWidget):
    def __init__(self):super().__init__();self.rows=deque(maxlen=300);self.setMinimumHeight(85)
    def push(self,value):
        now=time.monotonic()
        if not self.rows or now-self.rows[-1][0]>=.2:self.rows.append((now,value));self.update()
    def paintEvent(self,event):
        p=QtGui.QPainter(self);p.setRenderHint(QtGui.QPainter.Antialiasing);p.fillRect(self.rect(),QtGui.QColor('#eef3f8'))
        rows=[r for r in self.rows if time.monotonic()-r[0]<=30];valid=[v for _,v in rows if v is not None];high=max(30,min(300,max(valid,default=0)*1.15));area=self.rect().adjusted(35,18,-8,-17)
        p.setPen(QtGui.QColor('#62758c'));p.drawText(7,13,'RTT · ms');p.drawText(4,area.top()+8,f'{high:.0f}');p.drawText(16,area.bottom(),'0')
        path=QtGui.QPainterPath();down=False;now=time.monotonic()
        for t,v in rows:
            x=area.right()+(t-now)*area.width()/30
            if v is None:down=False;continue
            pt=QtCore.QPointF(x,area.bottom()-min(v,high)/high*area.height())
            if down:path.lineTo(pt)
            else:path.moveTo(pt);down=True
        p.setPen(QtGui.QPen(QtGui.QColor('#2568a8'),2));p.drawPath(path);p.setPen(QtGui.QColor('#62758c'));p.drawText(area.left(),self.height()-3,'−30s');p.drawText(area.right()-22,self.height()-3,'현재')

class Attitude(W.QWidget):
    def __init__(self):super().__init__();self.gravity=None;self.setFixedHeight(105)
    def paintEvent(self,event):
        p=QtGui.QPainter(self);p.setRenderHint(QtGui.QPainter.Antialiasing);p.fillRect(self.rect(),QtGui.QColor('#e8eef5'))
        if not self.gravity:p.setPen(QtGui.QColor('#6a7d92'));p.drawText(self.rect(),QtCore.Qt.AlignCenter,'IMU —');return
        x,y,z=self.gravity;roll=math.degrees(math.atan2(-y,-z));pitch=math.degrees(math.atan2(x,math.sqrt(y*y+z*z)))
        p.save();p.setClipRect(self.rect().adjusted(0,0,0,-22));p.translate(self.width()/2,self.height()/2-8);p.rotate(-roll);p.translate(0,pitch*.8)
        p.fillRect(QtCore.QRectF(-1000,-1000,2000,1000),QtGui.QColor('#a4c5df'));p.fillRect(QtCore.QRectF(-1000,0,2000,1000),QtGui.QColor('#b5a18a'));p.setPen(QtGui.QPen(QtGui.QColor('white'),2));p.drawLine(-1000,0,1000,0);p.restore()
        p.setPen(QtGui.QPen(QtGui.QColor('#263d57'),2));p.drawLine(self.width()//2-30,42,self.width()//2-5,42);p.drawLine(self.width()//2+5,42,self.width()//2+30,42)
        p.setPen(QtGui.QColor('#263d57'));p.drawText(8,self.height()-7,f'roll {roll:+.1f}°    pitch {pitch:+.1f}°')
    def update_status(self,st,fresh):self.gravity=st.get('gravity') if fresh else None;self.update()

class Window(W.QMainWindow):
    def __init__(self,offline=False):
        super().__init__();self.offline=offline;self.cfg=json.loads((ROOT/'config/operations.json').read_text());self.client=RuntimeClient(self.cfg['robot_host']);self.ssh=self.client.ssh
        self.pool=concurrent.futures.ThreadPoolExecutor(max_workers=3);self.signals=Signals();self.signals.done.connect(self.result);self.pending=set();self.status={};self.unit={};self.last_error='';self.motor_note=None;self.next_poll=0;self.closed=False;self.active_settings=None
        self.setWindowTitle('OpenDuck 관제 · '+HUD_BUILD);self.resize(1500,920);self.setMinimumSize(1220,790)
        self.setStyleSheet('''QWidget{font-family:"Noto Sans CJK KR";font-size:12px;color:#21344b;} QMainWindow{background:#f1f4f8;} QGroupBox{background:white;border:1px solid #d3deea;border-radius:5px;margin-top:10px;padding:12px 8px 6px;} QGroupBox::title{subcontrol-origin:margin;left:8px;padding:0 4px;} QPushButton{padding:7px 12px;border:1px solid #b7c8d9;border-radius:4px;background:#fff;} QPushButton:hover{background:#e1edf8;} QPushButton:disabled{color:#98a7b6;background:#e9eef4;} QPushButton#run{background:#205f9e;color:white;} QPushButton#release{background:#b62e40;color:white;} QComboBox,QSpinBox,QDoubleSpinBox,QLineEdit{background:#fff;min-height:24px;border:1px solid #c7d4e2;border-radius:3px;} QPlainTextEdit{background:#fff;border:1px solid #cedae7;} QHeaderView::section{background:#e8eff7;padding:4px;border:0;}''')
        central=W.QWidget();self.setCentralWidget(central);outer=W.QVBoxLayout(central);outer.setContentsMargins(12,8,12,8);outer.setSpacing(6)
        top=W.QHBoxLayout();title=W.QLabel('OpenDuck');title.setStyleSheet('font-size:23px;font-weight:700;');top.addWidget(title)
        self.run_button=self.button('실행',self.toggle_run,top,'run');self.ready_button=self.button('READY',lambda:self.start_robot(True),top)
        self.restart_button=self.button('적용 / 재시작',self.restart_robot,top);self.release_button=self.button('RE · 토크 OFF',self.release_robot,top,'release')
        top.addStretch();self.button('학습 / Isaac',self.show_training,top);self.button('TensorBoard',self.open_tb,top);self.button('로그',self.show_logs,top);version=W.QLabel(HUD_BUILD);version.setStyleSheet('color:#7e8da1;');top.addWidget(version);outer.addLayout(top)
        strip=W.QHBoxLayout();self.states={}
        for key in ['pad','link','rt','mode','record']:
            l=W.QLabel('—');l.setStyleSheet('padding:4px 9px;background:#e3eaf2;border-radius:3px;');self.states[key]=l;strip.addWidget(l)
        strip.addStretch();self.error_label=W.QLabel('');self.error_label.setStyleSheet('color:#b3293d;');self.error_label.setMaximumWidth(650);strip.addWidget(self.error_label);outer.addLayout(strip)
        self.settings=SettingsPanel(ROOT,self.cfg,self.refresh_policies,self.deploy_policy);self.settings.setParent(self);self.settings.hide()
        self.experiments=ExperimentPanel(lambda action,**kw:operator_request(action,**kw),self.settings.values);self.experiments.setParent(self);self.experiments.hide()
        self.joints=JointPanel(self.pool);self.joints.setParent(self);self.joints.hide()
        split=W.QSplitter(QtCore.Qt.Horizontal);split.setChildrenCollapsible(False);outer.addWidget(split,1)
        controls=W.QWidget();controls.setMinimumWidth(285);controls.setMaximumWidth(350);cv=W.QVBoxLayout(controls);cv.setContentsMargins(0,0,3,0);cv.setSpacing(5);split.addWidget(controls)
        self.build_controls(cv)
        mid=W.QWidget();mv=W.QVBoxLayout(mid);mv.setContentsMargins(3,0,3,0);mv.setSpacing(6);split.addWidget(mid)
        self.attitude=Attitude();mv.addWidget(self.attitude);mv.addWidget(self.joints.pose,3);self.joints.trace.setMinimumHeight(155);mv.addWidget(self.joints.trace,2)
        self.command_label=W.QLabel('vx —    vy —    wz —');self.command_label.setStyleSheet('font-size:16px;font-weight:650;padding:5px;');mv.addWidget(self.command_label)
        right=W.QWidget();rv=W.QVBoxLayout(right);rv.setContentsMargins(3,0,0,0);rv.setSpacing(6);split.addWidget(right)
        metrics=W.QGroupBox('실측');grid=W.QGridLayout(metrics);self.metrics={}
        for i,(key,label) in enumerate([('voltage','배터리'),('temp','온도'),('rms','관절 RMS'),('hz','제어 주기'),('loop','처리 시간'),('yaw','방위 오차'),('gyro','yaw 속도'),('torque','다리 토크')]):
            box=W.QVBoxLayout();box.addWidget(W.QLabel(label));l=W.QLabel('—');l.setStyleSheet('font-size:19px;font-weight:650;');box.addWidget(l);grid.addLayout(box,i//4,i%4);self.metrics[key]=l
        rv.addWidget(metrics);rv.addWidget(self.joints.table,1)
        self.applied=W.QLabel('');self.applied.setWordWrap(True);rv.addWidget(self.applied)
        self.history=History();rv.addWidget(self.history);self.network_label=W.QLabel();rv.addWidget(self.network_label)
        split.setSizes([310,410,730])
        fixed=W.QGroupBox('고정 명령 시험');fv=W.QHBoxLayout(fixed);fv.setContentsMargins(8,14,8,6);e=self.experiments
        e.preset.setMinimumWidth(90);fv.addWidget(e.preset)
        for label,w in zip(['vx m/s','vy m/s','wz rad/s'],e.command):fv.addWidget(W.QLabel(label));w.setMaximumWidth(95);fv.addWidget(w)
        fv.addWidget(W.QLabel('시험 s'));e.duration.setMaximumWidth(85);fv.addWidget(e.duration);e.timed.setText('시험');e.held.setText('누름 실행');fv.addWidget(e.timed);fv.addWidget(e.held)
        self.button('시험 중지',lambda:e.stop('사용자 중지'),fv);self.button('실측 / 결과 저장',self.show_measurement,fv);e.progress.setMaximumWidth(100);fv.addWidget(e.progress);outer.addWidget(fixed)
        bottom=W.QHBoxLayout();self.session_label=W.QLabel();bottom.addWidget(self.session_label);bottom.addStretch();self.test_result=W.QLabel();bottom.addWidget(self.test_result);outer.addLayout(bottom)
        self.message=W.QPlainTextEdit();self.message.setReadOnly(True);self.message.setMaximumBlockCount(1500);self.log_dialog=None;self.training_dialog=None;self.measurement_dialog=None
        self.timer=QtCore.QTimer(self);self.timer.timeout.connect(self.refresh);self.timer.start(100);self.refresh()
        if not offline:QtCore.QTimer.singleShot(100,self.initialize)
    def button(self,text,fn,layout,kind=None):
        b=W.QPushButton(text);b.clicked.connect(fn)
        if kind:b.setObjectName(kind)
        layout.addWidget(b);return b
    def build_controls(self,v):
        def group(title):g=W.QGroupBox(title);f=W.QFormLayout(g);f.setContentsMargins(8,17,8,6);f.setSpacing(4);v.addWidget(g);return f
        f=group('정책');s=self.settings.widgets
        for k,label in [('policy','기본'),('back_policy','후진')]:s[k].setMinimumWidth(0);s[k].setSizeAdjustPolicy(W.QComboBox.AdjustToMinimumContentsLengthWithIcon);s[k].setMinimumContentsLength(12);f.addRow(label,s[k])
        s['back_enabled'].setText('후진 정책');f.addRow(s['back_enabled'])
        row=W.QHBoxLayout();self.button('목록',self.refresh_policies,row);self.button('배포',self.deploy_policy,row);self.button('저장',self.settings.save,row);f.addRow(row)
        f=group('필터 / 서보')
        s['lpf_auto'].setText('LPF 자동');row=W.QHBoxLayout();row.addWidget(s['lpf_auto']);row.addWidget(s['lpf_alpha']);f.addRow('α',row)
        for k,label in [('pgain','P'),('dgain','D'),('current','전류 tick'),('rampin','READY s')]:f.addRow(label,s[k])
        f=group('방향 보정')
        for k,label in [('lean_back','몸통 보정 °'),('gyro_bias','gyro bias'),('path_yaw_clip','yaw clip')]:f.addRow(label,s[k])
        s['path_imu'].setText('IMU 방위 보정');f.addRow(s['path_imu']);f.addRow('중력',s['grav_src'])
        self.pad_label=W.QLabel('L: 전후·횡이동   R: 회전');self.pad_label.setStyleSheet('font-weight:650;');v.addWidget(self.pad_label)
        self.raw_label=W.QLabel();self.raw_label.setWordWrap(True);v.addWidget(self.raw_label)
        self.tag=W.QLineEdit();self.tag.setPlaceholderText('실험 메모');v.addWidget(self.tag);v.addStretch()
    def initialize(self):
        def work():
            subprocess.run(['systemctl','--user','start','duck-desktop.service','duck-ros-observer.service'],check=True,capture_output=True)
            return self.client.action('status')
        self.submit('연결',work);self.refresh_policies()
    def submit(self,name,fn):
        if self.closed or name in self.pending:return
        self.pending.add(name);f=self.pool.submit(fn)
        def done(f):
            try:r=(True,f.result())
            except Exception as e:r=(False,str(e))
            if not self.closed:self.signals.done.emit(name,r)
        f.add_done_callback(done)
    def result(self,name,result):
        self.pending.discard(name);ok,data=result
        if ok and name=='정책 목록':self.settings.set_catalog(data)
        elif ok and name in ('상태','연결'):
            self.unit=data
            if data.get('stop_reason'):self.last_error=data['stop_reason']
            elif data.get('ActiveState')=='failed':self.last_error=(data.get('log_tail') or '제어 종료').splitlines()[-1][-150:]
        elif ok and name in ('실행','READY','재시작'):self.last_error='';self.motor_note=None
        elif ok and name=='RE':self.motor_note='OFF 14축' if data.get('torque_off') else None
        elif ok and name=='배포':self.settings.widgets['policy'].setCurrentText(data);self.refresh_policies()
        if not ok:self.last_error=str(data)[-220:]
        if name!='상태' or not ok:self.message.appendPlainText(f'{name}: '+(str(data) if not ok else '완료'))
        self.refresh()
    def active(self):
        if 'ActiveState' in self.unit:return self.unit['ActiveState'] in ('active','activating','deactivating')
        st=self.status.get('receiver',{}).get('status',{})
        return describe(self.status)['transport_ok'] and st.get('mode') in ('ACTIVE','READY')
    def robot_options(self,ready=False):
        d=self.settings.values();self.active_settings=dict(d,ready_only=ready)
        return ['--session-tag',self.tag.text().strip() or 'HUD',*runtime_options(d,ready)]
    def start_robot(self,ready=False):
        if self.pending & {'실행','READY','재시작','종료','RE'}:return
        try:opts=self.robot_options(ready)
        except ValueError as e:self.last_error=str(e);return
        try:operator_request('reset')
        except OSError as e:self.last_error=str(e);return
        self.submit('READY' if ready else '실행',lambda:self.client.action('launch',opts))
    def toggle_run(self):
        if self.active():self.stop_robot()
        else:self.start_robot()
    def stop_robot(self):
        self.experiments.stop('종료')
        try:operator_request('estop')
        except OSError:pass
        self.submit('종료',lambda:self.client.action('stop'))
    def restart_robot(self):
        if self.pending & {'실행','READY','재시작','종료','RE'}:return
        try:opts=self.robot_options()
        except ValueError as e:self.last_error=str(e);return
        self.experiments.stop('재시작')
        def work():
            self.client.action('stop');operator_request('reset');return self.client.action('launch',opts)
        self.submit('재시작',work)
    def release_robot(self):
        self.experiments.stop('RE')
        try:operator_request('estop')
        except OSError:pass
        self.submit('RE',lambda:self.client.action('release'))
    def refresh_policies(self):self.submit('정책 목록',self.client.policies)
    def deploy_policy(self):
        if self.active():self.last_error='종료 후 배포';return
        p,_=W.QFileDialog.getOpenFileName(self,'ONNX 선택',str(Path.home()/'odm_out'),'ONNX (*.onnx)')
        if not p:return
        source=Path(p);meta=source.parent/'policy.meta.json'
        if not meta.exists():self.last_error='policy.meta.json 없음';return
        files=[source,meta];external=Path(str(source)+'.data')
        if external.exists():files.append(external)
        dest='/home/parksuho/policies/hud_'+str(time.time_ns())
        def work():
            self.client.remote(['mkdir','-p',dest]);subprocess.run(['scp','-q','-o','BatchMode=yes',*[str(x) for x in files],self.ssh[-1]+':'+dest+'/'],check=True,timeout=120);return dest+'/'+source.name
        self.submit('배포',work)
    def refresh(self):
        if self.closed:return
        s=read_status();self.status=s;h=describe(s);fresh=h['transport_ok'];st=s.get('receiver',{}).get('status',{}) if fresh else {}
        texts={'pad':'PAD 연결' if s.get('pad_connected') else 'PAD 대기','link':'통신 연결' if fresh else '통신 복구 중' if self.active() else '응답 대기','rt':'RT ON' if s.get('rt_held') else 'RT OFF','mode':'저전압 정지' if not self.active() and self.unit.get('stop_kind')=='brownout' else 'A 정지' if h['estop'] else 'READY' if st.get('control_mode')=='ready' else '운용' if self.active() else '대기','record':'REC' if st.get('mode') in ('ACTIVE','READY') else 'REC —'}
        for k,text in texts.items():self.states[k].setText(text)
        self.states['link'].setStyleSheet('padding:4px 9px;border-radius:3px;background:'+('#dcf0e8' if fresh else '#ffe9d4'))
        busy=bool(self.pending & {'실행','READY','재시작','종료','RE'});self.run_button.setText('종료' if self.active() else '실행');self.run_button.setEnabled(not busy);self.ready_button.setEnabled(not busy and not self.active());self.restart_button.setEnabled(not busy);self.release_button.setEnabled('RE' not in self.pending)
        self.error_label.setText(self.last_error[:90]);self.error_label.setToolTip(self.last_error)
        self.joints.update_status(st,fresh);self.attitude.update_status(st,fresh);self.experiments.update_status(s)
        c=s.get('receiver',{}).get('command',s.get('command',[0,0,0]));self.command_label.setText(f'vx {c[0]:+.3f}   vy {c[1]:+.3f} m/s   wz {c[2]:+.3f} rad/s')
        raw=s.get('pad',{}).get('raw_command',[0,0,0]);self.raw_label.setText(f'L y {raw[0]:+.2f}   L x {raw[1]:+.2f}\nR x {raw[2]:+.2f}')
        def val(k,fmt):v=st.get(k);return fmt.format(v) if v is not None else '—'
        self.metrics['voltage'].setText(val('voltage_min','{:.1f} V'));self.metrics['temp'].setText(val('temperature_max','{:.0f} °C'));self.metrics['loop'].setText(val('loop_ms','{:.1f} ms'));self.metrics['yaw'].setText(val('yaw_error_deg','{:+.1f}°'));self.metrics['gyro'].setText(f"{st['gyro'][2]:+.3f} rad/s" if st.get('gyro') else '—')
        self.metrics['torque'].setText(val('torque_legs','{}/10 ON') if st else self.motor_note or '—')
        mask=st.get('measured_joint_mask',[]);errors=[p-g for p,g,m in zip(st.get('position',[]),st.get('goal',[]),mask) if m];rms=math.sqrt(sum(x*x for x in errors)/len(errors)) if errors else None;self.metrics['rms'].setText(f'{math.degrees(rms):.2f}°' if rms is not None else '—')
        if not hasattr(self,'step_samples'):self.step_samples=deque(maxlen=25)
        if st.get('mode') not in ('ACTIVE','READY'):self.step_samples.clear()
        step=st.get('step');t=st.get('joint_sample_ns')
        if step is not None and t and (not self.step_samples or step!=self.step_samples[-1][1]):
            if self.step_samples and step<self.step_samples[-1][1]:self.step_samples.clear()
            self.step_samples.append((t,step))
        hz=(self.step_samples[-1][1]-self.step_samples[0][1])*1e9/(self.step_samples[-1][0]-self.step_samples[0][0]) if fresh and len(self.step_samples)>1 and self.step_samples[-1][0]>self.step_samples[0][0] else None
        self.metrics['hz'].setText(f'{hz:.1f} Hz' if hz is not None else '—')
        pid=st.get('applied_pid');self.applied.setText(f"{st.get('policy_name','—')}   α {st.get('applied_lpf','—')}   P/D/Imax {pid or '—'}")
        net=s.get('network',{});p95=net.get('rtt_p95_ms');self.network_label.setText(f"TX {net.get('tx_hz',0):.0f} / ACK {net.get('ack_hz',0):.0f} Hz   p95 {p95:.1f} ms" if p95 is not None else 'RTT —');self.history.push(s.get('rtt_ms') if fresh else None)
        self.session_label.setText(Path(s.get('session','—')).name);self.test_result.setText(self.experiments.result.text()[:100])
        if not self.offline and time.monotonic()>=self.next_poll:
            self.next_poll=time.monotonic()+3;self.submit('상태',lambda:self.client.action('status'))
    def show_measurement(self):
        if self.measurement_dialog is None:
            d=self.measurement_dialog=W.QDialog(self);d.setWindowTitle('실측 / 결과');layout=W.QFormLayout(d)
            for k,label in [('forward_m','전후 m'),('lateral_m','횡이동 m'),('heading_deg','방위 °')]:layout.addRow(label,self.experiments.observed[k])
            layout.addRow(self.experiments.measured);layout.addRow('조건',self.experiments.note);b=W.QPushButton('저장');b.clicked.connect(self.experiments.save);layout.addRow(b);layout.addRow(self.experiments.result);layout.addRow(self.experiments.report);d.resize(600,450)
        self.measurement_dialog.show();self.measurement_dialog.raise_()
    def show_logs(self):
        if not self.log_dialog:
            self.log_dialog=W.QDialog(self);self.log_dialog.setWindowTitle('운용 로그');v=W.QVBoxLayout(self.log_dialog);v.addWidget(self.message);b=W.QPushButton('로그 폴더');b.clicked.connect(lambda:self.open_path(Path.home()/'odm_out'));v.addWidget(b);self.log_dialog.resize(1000,600)
        self.message.setPlainText(self.unit.get('log_tail','')+'\n'+self.message.toPlainText()[-5000:]);self.log_dialog.show();self.log_dialog.raise_()
    def show_training(self):
        if self.training_dialog is None:self.training_dialog=TrainingDialog(self)
        self.training_dialog.show();self.training_dialog.raise_()
    def open_tb(self):
        self.submit('TensorBoard',lambda:subprocess.run(['/usr/bin/python3',str(ROOT/'scripts/training_monitor.py'),'open'],check=True,capture_output=True,text=True).stdout)
    def open_path(self,path):QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(str(path)))
    def event(self,event):
        if event.type()==QtCore.QEvent.WindowDeactivate and hasattr(self,'experiments'):self.experiments.stop('창 비활성화')
        return super().event(event)
    def closeEvent(self,event):
        self.experiments.stop('종료')
        if not self.offline and self.active():self.stop_robot()
        self.timer.stop();self.joints.clock.stop();self.experiments.timer.stop();self.closed=True;self.pool.shutdown(wait=False);event.accept()

def main():
    app=W.QApplication(sys.argv);app.setApplicationName('OpenDuck 관제');app.setDesktopFileName('openduck-control');window=Window();window.show();sys.exit(app.exec_())
if __name__=='__main__':main()
