"""CPU-only joint telemetry, URDF forward kinematics and offline log playback.

No command transport or hardware imports. Displayed angles retain URDF signs.
"""
from collections import deque
import ast
import json
import math
from pathlib import Path
import time
import xml.etree.ElementTree as ET
from PyQt5 import QtCore, QtGui, QtWidgets as W

ROOT=Path(__file__).resolve().parents[1]
mod=ast.parse((ROOT/'source/open_duck_mini_isaaclab/joint_order.py').read_text())
NAMES=next(ast.literal_eval(n.value) for n in mod.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='ACTUATOR_JOINT_NAMES' for t in n.targets))
LEG=[i for i,n in enumerate(NAMES) if n.startswith(('left_','right_'))]
LABELS=['왼 고관절 yaw','왼 고관절 roll','왼 고관절 pitch','왼 무릎','왼 발목','목 pitch','머리 pitch','머리 yaw','머리 roll','오른 고관절 yaw','오른 고관절 roll','오른 고관절 pitch','오른 무릎','오른 발목']

def mul(a,b):return [[sum(a[i][k]*b[k][j] for k in range(4)) for j in range(4)] for i in range(4)]
def eye():return [[float(i==j) for j in range(4)] for i in range(4)]
def rotate(axis,q):
    x,y,z=axis;n=math.sqrt(x*x+y*y+z*z)
    if not n:return eye()
    x,y,z=x/n,y/n,z/n;c=math.cos(q);s=math.sin(q);d=1-c
    a=eye();a[0][:3]=[c+x*x*d,x*y*d-z*s,x*z*d+y*s];a[1][:3]=[y*x*d+z*s,c+y*y*d,y*z*d-x*s];a[2][:3]=[z*x*d-y*s,z*y*d+x*s,c+z*z*d];return a

def vec(el,key,default='0 0 0'):return [float(x) for x in (el.get(key,default) if el is not None else default).split()]

class Kinematics:
    def __init__(self,path):
        root=ET.parse(path).getroot();self.joints=[];self.limits={}
        for j in root.findall('joint'):
            r,p,y=vec(j.find('origin'),'rpy');t=mul(mul(rotate([0,0,1],y),rotate([0,1,0],p)),rotate([1,0,0],r))
            xyz=vec(j.find('origin'),'xyz')
            for i in range(3):t[i][3]=xyz[i]
            name=j.get('name');lim=j.find('limit')
            if lim is not None:self.limits[name]=(float(lim.get('lower','-3.14')),float(lim.get('upper','3.14')))
            self.joints.append((name,j.find('parent').get('link'),j.find('child').get('link'),t,vec(j.find('axis'),'xyz','1 0 0'),j.get('type')))
        children={j[2] for j in self.joints};self.root=next(j[1] for j in self.joints if j[1] not in children)
    def positions(self,q):
        frames={self.root:eye()};pending=list(self.joints);edges=[]
        while pending:
            changed=False
            for j in pending[:]:
                name,parent,child,t,axis,kind=j
                if parent not in frames:continue
                a=mul(frames[parent],t);b=mul(a,rotate(axis,float(q.get(name,0)))) if kind in ('revolute','continuous') else a
                frames[child]=b;pending.remove(j);changed=True
                edges.append((parent,child,name))
            if not changed:raise ValueError('Disconnected/cyclic URDF joint tree')
        return {k:tuple(v[i][3] for i in range(3)) for k,v in frames.items()},edges

def load_frames(path):
    frames=deque(maxlen=50000)
    with Path(path).open() as f:
        for line in f:
            r=json.loads(line)
            if r.get('kind')!='control' or len(r.get('position',[]))!=14:continue
            frames.append({k:r[k] for k in ('position','velocity','goal','target','current','voltage','temperature','errors','step','t_s','joint_sample_ns') if k in r})
    if not frames:raise ValueError('관절 control 기록이 있는 JSONL을 선택하세요.')
    return list(frames)

class Pose(W.QWidget):
    def __init__(self,model):
        super().__init__();self.model=model;self.data=None;self.view='사선';self.setMinimumSize(280,220)
    def paintEvent(self,event):
        p=QtGui.QPainter(self);p.setRenderHint(QtGui.QPainter.Antialiasing)
        area=self.rect().adjusted(14,32,-14,-25);p.fillRect(self.rect(),QtGui.QColor('#f0f4f8'))
        p.setPen(QtGui.QColor('#566980'));p.drawText(12,21,'URDF 관절 기구학 · 몸통 기준')
        if not self.data:
            p.drawText(area,QtCore.Qt.AlignCenter,'실측 대기\n배터리 운용 또는 로그 재생');return
        def project(v):
            x,y,z=v
            return (-y,z) if self.view=='정면' else ((x,z) if self.view=='측면' else (.72*x-.69*y,z+.22*x+.23*y))
        actual,edges=self.model.positions(dict(zip(NAMES,self.data['position'])))
        goal,_=self.model.positions(dict(zip(NAMES,self.data.get('goal',self.data['position']))))
        # Fixed framing keeps changing poses comparable across time.
        scale=min(area.width()/.38,area.height()/.40);cx=area.center().x();cy=area.top()+area.height()*.57
        def pt(v):a,b=project(v);return QtCore.QPointF(cx+a*scale,cy-b*scale)
        for points,dashed in ((goal,True),(actual,False)):
            for parent,child,name in edges:
                if name in ('trunk_fixed','imu_fixed'):continue
                head=name.startswith(('head','neck'))
                color=QtGui.QColor('#cc9bc6' if head else '#35445b');color.setAlpha(145 if dashed else 255)
                p.setPen(QtGui.QPen(color,2 if dashed else 5,QtCore.Qt.DashLine if dashed else QtCore.Qt.SolidLine,QtCore.Qt.RoundCap))
                p.drawLine(pt(points[parent]),pt(points[child]))
            if not dashed:
                for name,_,child,_,_,kind in self.model.joints:
                    if kind=='fixed':continue
                    p.setBrush(QtGui.QColor('#eec8ec'));p.setPen(QtGui.QPen(QtGui.QColor('#35445b'),1));p.drawEllipse(pt(points[child]),3.5,3.5)
        p.setPen(QtGui.QColor('#566980'));p.drawText(12,self.height()-9,'실선: 실측*  ·  파선: 전송 목표  ·  *머리: 고정 가정')

class Trace(W.QWidget):
    def __init__(self):
        super().__init__();self.rows=deque(maxlen=1200);self.index=0;self.setMinimumHeight(160)
    def paintEvent(self,event):
        p=QtGui.QPainter(self);p.setRenderHint(QtGui.QPainter.Antialiasing);p.fillRect(self.rect(),QtGui.QColor('white'))
        i=self.index;valid=[r for r in self.rows if i<len(r[1]) and r[3][i]]
        if valid:valid=[r for r in valid if r[0]>=valid[-1][0]-10]
        p.setPen(QtGui.QColor('#243a55'));p.drawText(12,22,LABELS[i]+' · 최근 10초 · 실선 실측 / 파선 전송 목표 (°)')
        if len(valid)<2:p.drawText(12,52,'실측 관절 기록을 기다립니다.');return
        errors=[r[1][i]-r[2][i] for r in valid];rms=math.sqrt(sum(x*x for x in errors)/len(errors))
        p.drawText(12,43,f'추종 RMS {rms:.4f} rad ({math.degrees(rms):.2f}°) · URDF 원래 부호 · 좌우 비교용 부호 변환 없음')
        rect=self.rect().adjusted(58,57,-15,-27);ys=[math.degrees(r[k][i]) for r in valid for k in (1,2)];lo=min(ys)-2;hi=max(ys)+2;t1=valid[-1][0]
        p.setPen(QtGui.QPen(QtGui.QColor('#dce4ed'),1));p.drawRect(rect)
        for j in range(3):
            y=rect.top()+j*rect.height()/2
            p.setPen(QtGui.QColor('#566980'));p.drawText(3,int(y+4),f'{hi-(hi-lo)*j/2:.1f}')
            p.setPen(QtGui.QPen(QtGui.QColor('#dce4ed'),1));p.drawLine(QtCore.QPointF(rect.left(),y),QtCore.QPointF(rect.right(),y))
        for k in (1,2):
            path=QtGui.QPainterPath()
            for j,r in enumerate(valid):
                point=QtCore.QPointF(rect.right()+(r[0]-t1)*rect.width()/10,rect.bottom()-(math.degrees(r[k][i])-lo)/(hi-lo)*rect.height())
                if j==0:path.moveTo(point)
                else:path.lineTo(point)
            color=QtGui.QColor('#205ea6');color.setAlpha(255 if k==1 else 153)
            p.setPen(QtGui.QPen(color,2,QtCore.Qt.SolidLine if k==1 else QtCore.Qt.DashLine));p.drawPath(path)
        p.setPen(QtGui.QColor('#566980'));p.drawText(rect.left(),self.height()-7,'−10초');p.drawText(rect.right()-30,self.height()-7,'현재')

class JointPanel(W.QWidget):
    loaded=QtCore.pyqtSignal(object)
    def __init__(self,pool):
        super().__init__();self.pool=pool;self.model=Kinematics(ROOT/'robot/robot.urdf');self.frames=[];self.key=None;self.last_new=0;self.live={};self.live_ok=False;self.playing=False
        v=W.QVBoxLayout(self);v.setContentsMargins(14,12,14,12)
        row=W.QHBoxLayout();self.mode=W.QComboBox();self.mode.addItems(['실시간','로그 재생']);self.mode.currentIndexChanged.connect(self.switch_mode);row.addWidget(self.mode)
        b=W.QPushButton('관절 로그 열기');b.clicked.connect(self.open_log);row.addWidget(b)
        self.play=W.QPushButton('재생 / 일시정지');self.play.clicked.connect(self.toggle);row.addWidget(self.play)
        self.view=W.QComboBox();self.view.addItems(['사선','정면','측면']);self.view.currentTextChanged.connect(self.set_view);row.addWidget(self.view);row.addStretch();v.addLayout(row)
        self.note=W.QLabel('실측 대기');self.note.setWordWrap(True);v.addWidget(self.note)
        split=W.QSplitter();self.pose=Pose(self.model);split.addWidget(self.pose)
        self.table=W.QTableWidget(14,9);self.table.setHorizontalHeaderLabels(['관절','값 출처','각도 °','목표 °','오차 °','rad/s','전류 A','온도 °C','전압 V']);self.table.verticalHeader().hide();self.table.setEditTriggers(W.QAbstractItemView.NoEditTriggers);self.table.setSelectionBehavior(W.QAbstractItemView.SelectRows)
        self.table.setStyleSheet('QTableWidget{padding:0;font-size:12px;} QHeaderView::section{padding:5px;}')
        self.table.setMinimumHeight(335)
        self.table.horizontalHeader().setSectionResizeMode(W.QHeaderView.ResizeToContents);self.table.horizontalHeader().setStretchLastSection(True);self.table.setColumnWidth(0,130)
        self.table.currentCellChanged.connect(lambda row,*_:self.select(row));self.table.setCurrentCell(3,0)
        self.table.verticalHeader().setMinimumSectionSize(20)
        for i,name in enumerate(LABELS):self.table.setItem(i,0,W.QTableWidgetItem(name));self.table.setRowHeight(i,21)
        split.addWidget(self.table);split.setSizes([310,700]);v.addWidget(split,3)
        self.trace=Trace();self.trace.index=3;v.addWidget(self.trace,2)
        self.slider=W.QSlider(QtCore.Qt.Horizontal);self.slider.setRange(0,0);self.slider.valueChanged.connect(self.seek);v.addWidget(self.slider)
        self.loaded.connect(self.on_loaded);self.clock=QtCore.QTimer(self);self.clock.timeout.connect(self.tick);self.clock.start(100)
    def select(self,row):
        if hasattr(self,'trace') and row>=0:self.trace.index=row;self.trace.update()
    def set_view(self,text):self.pose.view=text;self.pose.update()
    def switch_mode(self):self.playing=False;self.trace.rows.clear();self.key=None;self.tick()
    def toggle(self):
        if self.mode.currentIndex()==1 and self.frames:self.playing=not self.playing
    def open_log(self):
        p,_=W.QFileDialog.getOpenFileName(self,'관절 JSONL 로그 선택',str(Path.home()/'odm_out'),'JSONL (*.jsonl)')
        if not p:return
        self.note.setText('로그 읽는 중…')
        f=self.pool.submit(load_frames,p)
        def done(f):
            try:self.loaded.emit((p,f.result(),None))
            except Exception as e:self.loaded.emit((p,None,str(e)))
        f.add_done_callback(done)
    def on_loaded(self,result):
        p,frames,error=result
        if error:self.note.setText(error);return
        self.frames=frames;self.mode.setCurrentIndex(1);self.slider.setRange(0,len(frames)-1);self.slider.setValue(0);self.trace.rows.clear();self.seek(0)
        self.note.setToolTip(str(p))
    def seek(self,index):
        if self.mode.currentIndex()==1 and self.frames:
            if self.trace.rows and self.frames[index].get('t_s',0)<self.trace.rows[-1][0]:self.trace.rows.clear()
            self.show_frame(self.frames[index],self.frames[index].get('t_s',index*.02),'로그 재생 · 네트워크/모터 명령 없음')
    def update_status(self,status,ok):
        self.live=status;self.live_ok=ok
        key=(status.get('step'),status.get('joint_sample_ns'))
        if key!=self.key:self.key=key;self.last_new=time.monotonic()
    def tick(self):
        if self.mode.currentIndex()==1:
            if self.playing and self.frames:
                index=self.slider.value();target=self.frames[index].get('t_s',index*.02)+.1
                while index<len(self.frames)-1 and self.frames[index].get('t_s',index*.02)<target:index+=1
                self.slider.setValue(index)
                if index==len(self.frames)-1:self.playing=False
            return
        data=self.live
        if not self.live_ok or data.get('mode') not in ('ACTIVE','READY') or time.monotonic()-self.last_new>1 or len(data.get('position',[]))!=14:
            self.trace.rows.clear();self.trace.update()
            self.note.setText('실측 대기 · BENCH에서는 모터를 읽지 않습니다. 관절 로그를 열어 오프라인으로 재생할 수 있습니다.');self.pose.data=None;self.pose.update();self.clear_values();return
        self.show_frame(data,data.get('joint_sample_ns',time.monotonic_ns())/1e9,'실시간 · 다리 10축 실측 / 머리 4축 고정 가정 · 몸통 이동·접지는 기구학 그림에서 추정하지 않음')
    def clear_values(self):
        for i in range(14):
            for j in range(1,9):self.table.setItem(i,j,W.QTableWidgetItem('—'))
    def show_frame(self,data,t,label):
        pos=data.get('position',[]);goal=data.get('goal',[])
        if len(pos)!=14 or len(goal)!=14:return
        if not all(isinstance(x,(float,int)) and math.isfinite(x) for x in pos+goal):return
        mask=data.get('measured_joint_mask',[i in LEG for i in range(14)])
        self.pose.data=data;self.pose.update();errs=[pos[i]-goal[i] for i in LEG if mask[i]]
        rms=math.sqrt(sum(x*x for x in errs)/len(errs)) if errs else 0
        self.note.setText(label+f'\n다리 추종 RMS {rms:.4f} rad ({math.degrees(rms):.2f}°) · loop {data.get("loop_ms",0):.1f} ms')
        if not self.trace.rows or t!=self.trace.rows[-1][0]:self.trace.rows.append((t,pos,goal,mask));self.trace.update()
        for i,name in enumerate(NAMES):
            k=LEG.index(i) if i in LEG else None
            def leg_value(key,fmt):
                a=data.get(key,[])
                return fmt.format(a[k]) if k is not None and k<len(a) else '—'
            velocity=data.get('velocity',[])
            vals=['실측' if mask[i] else '고정 가정',f'{math.degrees(pos[i]):+.1f}',f'{math.degrees(goal[i]):+.1f}',f'{math.degrees(pos[i]-goal[i]):+.2f}' if mask[i] else '—',f'{velocity[i]:+.2f}' if mask[i] and len(velocity)==14 else '—',leg_value('current','{:+.3f}'),leg_value('temperature','{:.0f}'),leg_value('voltage','{:.1f}')]
            for j,value in enumerate(vals,1):
                item=W.QTableWidgetItem(value);item.setTextAlignment(QtCore.Qt.AlignRight|QtCore.Qt.AlignVCenter if j>1 else QtCore.Qt.AlignCenter)
                low,high=self.model.limits.get(name,(-math.inf,math.inf))
                if j==2 and not low<=pos[i]<=high:item.setBackground(QtGui.QColor('#ffd8dc'));item.setToolTip('URDF 관절 한계 밖')
                if not mask[i]:item.setForeground(QtGui.QColor('#8895a5'))
                self.table.setItem(i,j,item)
