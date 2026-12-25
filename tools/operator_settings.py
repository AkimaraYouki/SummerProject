"""Actual runtime arguments and editable operator settings. No hardware imports."""
from pathlib import Path
import json
import math
from PyQt5 import QtCore,QtWidgets as W

DEFAULTS=dict(policy='/home/parksuho/v92_eps001/policy.onnx',back_policy='/home/parksuho/v90_eps001/policy.onnx',back_enabled=True,lpf_auto=True,lpf_alpha=.7,pgain=1402,dgain=4700,current=700,rampin=3.,lean_back=0.,gyro_bias=0.,path_imu=True,path_yaw_clip=.5,grav_src='fused')


def runtime_options(values,ready_only=False):
    d=dict(DEFAULTS,**values)
    for key,low,high in [('lpf_alpha',0,.99),('pgain',0,16383),('dgain',0,16383),('current',1,1193),('rampin',.5,30),('lean_back',-15,15),('gyro_bias',-1,1),('path_yaw_clip',0,3.14)]:
        value=float(d[key])
        if not math.isfinite(value) or not low<=value<=high:raise ValueError(key+' 값 범위 오류')
    if not str(d['policy']).startswith('/'):raise ValueError('Jetson의 절대 정책 경로를 선택하세요.')
    args=['--onnx',d['policy']]
    if d['back_enabled'] and not ready_only:
        if not str(d['back_policy']).startswith('/'):raise ValueError('후진 정책의 절대 경로를 선택하세요.')
        args+=['--onnx-back',d['back_policy']]
    else:args+=['--no-back-policy']
    for key,flag in [('pgain','--pgain'),('dgain','--dgain'),('current','--current'),('rampin','--rampin'),('lean_back','--lean-back'),('gyro_bias','--gyro-bias')]:args += [flag,str(d[key])]
    if not d['lpf_auto']:args+=['--action-lpf-alpha',str(d['lpf_alpha'])]
    args += ['--path-imu'] if d['path_imu'] else ['--no-path-imu']
    args += ['--path-yaw-clip',str(d['path_yaw_clip'] if d['path_imu'] else 0),'--grav-src',d['grav_src']]
    if ready_only:args+=['--zero-action']
    return args


class SettingsPanel(W.QWidget):
    changed=QtCore.pyqtSignal()
    def __init__(self,root,cfg,refresh_callback,deploy_callback=None):
        super().__init__();self.path=root/'config/operator_profile.json';self.widgets={};self.catalog={}
        data=dict(DEFAULTS,policy=cfg['policy'],back_policy=cfg['policy_back'])
        try:data.update(json.loads(self.path.read_text()))
        except (OSError,ValueError):pass
        outer=W.QVBoxLayout(self);scroll=W.QScrollArea();scroll.setWidgetResizable(True);scroll.setFrameShape(W.QFrame.NoFrame);body=W.QWidget();v=W.QVBoxLayout(body)
        note=W.QLabel('정책·필터·게인은 다음 실기 시작 / Reset 재시작 때 적용됩니다. 실행 중 값은 운용 탭의 적용 상태에서 확인합니다.');note.setWordWrap(True);v.addWidget(note)
        g=W.QGroupBox('정책 선택 · Jetson ONNX');f=W.QFormLayout(g)
        for key,label in [('policy','전진 / 기본 정책'),('back_policy','후진 전용 정책')]:
            c=W.QComboBox();c.setEditable(True);c.addItem(data[key]);c.setCurrentText(data[key]);self.widgets[key]=c;f.addRow(label,c)
        b=W.QCheckBox('후진 명령에서 별도 정책 사용');b.setChecked(data['back_enabled']);self.widgets['back_enabled']=b;f.addRow(b)
        row=W.QHBoxLayout();refresh=W.QPushButton('Jetson 정책 목록 새로고침');refresh.clicked.connect(refresh_callback);row.addWidget(refresh);self.inspect=W.QPushButton('선택 정책 메타 확인');row.addWidget(self.inspect);f.addRow(row)
        if deploy_callback:
            deploy=W.QPushButton('PC ONNX 묶음을 Jetson에 배포');deploy.clicked.connect(deploy_callback);f.addRow(deploy)
        self.metadata=W.QPlainTextEdit();self.metadata.setReadOnly(True);self.metadata.setMaximumHeight(125);f.addRow(self.metadata);v.addWidget(g)
        g=W.QGroupBox('액션 필터 · 서보 설정');f=W.QFormLayout(g)
        self.add_bool(f,'lpf_auto','정책 meta의 정지/보행 LPF 사용',data)
        self.add_num(f,'lpf_alpha','LPF α · 수동 (0=필터 OFF)',0,.99,.05,3,data)
        self.add_num(f,'pgain','다리 Position P (0=펌웨어 기본)',0,16383,1,0,data)
        self.add_num(f,'dgain','다리 Position D (0=펌웨어 기본)',0,16383,1,0,data)
        self.add_num(f,'current','전류 제한 · tick (1 tick=2.69 mA)',1,1193,10,0,data)
        self.add_num(f,'rampin','현재 자세 → READY 보간 시간 (s)',.5,30,.5,1,data);v.addWidget(g)
        g=W.QGroupBox('방향·몸통 오차 보정');f=W.QFormLayout(g)
        self.add_num(f,'lean_back','몸통 뒤로 기울임 보정 (°)',-15,15,.5,2,data)
        self.add_num(f,'gyro_bias','자이로 z 바이어스 (rad/s)',-1,1,.001,4,data)
        self.add_bool(f,'path_imu','IMU 적분으로 방위 오차 입력',data)
        self.add_num(f,'path_yaw_clip','방위 오차 제한 (rad, 0=OFF)',0,3.14,.05,3,data)
        c=W.QComboBox();c.addItems(['fused','accel']);c.setCurrentText(data['grav_src']);self.widgets['grav_src']=c;f.addRow('중력 관측 입력',c);v.addWidget(g)
        row=W.QHBoxLayout();save=W.QPushButton('프로필 저장');save.clicked.connect(self.save);row.addWidget(save);restore=W.QPushButton('기본값 복원');restore.clicked.connect(lambda:self.set_values(DEFAULTS));row.addWidget(restore);v.addLayout(row)
        self.preview=W.QPlainTextEdit();self.preview.setReadOnly(True);self.preview.setMaximumHeight(90);v.addWidget(self.preview);v.addStretch();scroll.setWidget(body);outer.addWidget(scroll)
        for key,w in self.widgets.items():
            if isinstance(w,W.QComboBox):w.currentTextChanged.connect(self.update_preview)
            elif isinstance(w,W.QCheckBox):w.toggled.connect(self.update_preview)
            else:w.valueChanged.connect(self.update_preview)
        self.update_preview()
    def add_num(self,f,key,label,lo,hi,step,dec,data):
        w=W.QDoubleSpinBox() if dec else W.QSpinBox();w.setRange(lo,hi);w.setSingleStep(step)
        if dec:w.setDecimals(dec)
        w.setValue(data[key]);self.widgets[key]=w;f.addRow(label,w)
    def add_bool(self,f,key,label,data):
        w=W.QCheckBox(label);w.setChecked(data[key]);self.widgets[key]=w;f.addRow(w)
    def values(self):
        d={}
        for k,w in self.widgets.items():d[k]=w.currentText().strip() if isinstance(w,W.QComboBox) else w.isChecked() if isinstance(w,W.QCheckBox) else w.value()
        return d
    def set_values(self,data):
        for k,value in data.items():
            if k not in self.widgets:continue
            w=self.widgets[k]
            if isinstance(w,W.QComboBox):w.setCurrentText(str(value))
            elif isinstance(w,W.QCheckBox):w.setChecked(bool(value))
            else:w.setValue(value)
    def update_preview(self,*_):
        self.widgets['lpf_alpha'].setEnabled(not self.widgets['lpf_auto'].isChecked())
        self.widgets['back_policy'].setEnabled(self.widgets['back_enabled'].isChecked())
        try:self.preview.setPlainText('次回 적용 인자: '.replace('次回','다음')+' '.join(runtime_options(self.values())))
        except ValueError as e:self.preview.setPlainText(str(e))
        self.show_metadata()
        self.changed.emit()
    def save(self):
        d=self.values()
        try:runtime_options(d)
        except ValueError as e:self.preview.appendPlainText(str(e));return
        self.path.write_text(json.dumps(d,indent=2)+'\n');self.preview.appendPlainText('프로필 저장 완료 · 다음 실기 시작 때 적용')
    def set_catalog(self,items):
        for key in ('policy','back_policy'):
            w=self.widgets[key];keep=w.currentText();w.blockSignals(True);w.clear();w.addItems([x['path'] for x in items]);w.setCurrentText(keep);w.blockSignals(False)
        self.catalog={x['path']:x for x in items}
        self.show_metadata()
    def show_metadata(self):
        path=self.widgets['policy'].currentText();info=self.catalog.get(path)
        self.metadata.setPlainText(json.dumps(info,ensure_ascii=False,indent=2) if info else '정책 목록을 새로고침하거나 Jetson ONNX 절대 경로를 입력하세요.')
