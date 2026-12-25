from pathlib import Path
import re,json,subprocess,time,shlex
from PyQt5 import QtCore,QtGui,QtWidgets as W
ROOT=Path(__file__).resolve().parents[1]
ACTIVE=Path('/media/parksuho/Extreme SSD/parksuho/open_duck_mini_isaaclab')
STUDY=Path.home()/'odm_out/friction_study_20261128'
TB='http://127.0.0.1:6006/'
class TrainingDialog(W.QDialog):
    def __init__(self,parent):
        super().__init__(parent);self.setWindowTitle('학습 · Isaac 재생');self.resize(1000,700)
        self.submit=parent.submit;self.message=parent.message;self.open_path=parent.open_path
        layout=W.QVBoxLayout(self);self.tabs=W.QTabWidget();layout.addWidget(self.tabs);self.build_training();self.refresh_study()
        self.timer=QtCore.QTimer(self);self.timer.timeout.connect(self.refresh_study);self.timer.start(2000)
    def button(self,text,slot,parent,kind=None):
        b=W.QPushButton(text);b.clicked.connect(slot);parent.addWidget(b);return b
    def build_training(self):
        page = W.QWidget()
        v = W.QVBoxLayout(page)
        v.setContentsMargins(18, 16, 18, 16)
        top = W.QHBoxLayout()
        self.button('TensorBoard 열기', self.open_tb, top, 'primary')
        self.button('학습 폴더 열기', lambda : self.open_path(STUDY), top)
        top.addStretch()
        v.addLayout(top)
        note = W.QLabel('현재 마찰 비교 · 같은 체크포인트·시드·학습량에서 범위만 변경합니다.\n학습 시 TensorBoard가 자동 실행됩니다. GPU 학습 중에는 별도 Isaac 재생을 띄우지 마세요.')
        note.setWordWrap(True)
        v.addWidget(note)
        controls = W.QGroupBox('기존 odm 명령으로 학습·재생')
        grid = W.QGridLayout(controls)
        self.version = W.QComboBox()
        self.version.addItems(['v92', 'v91', 'v90'])
        grid.addWidget(W.QLabel('버전'), 0, 0)
        grid.addWidget(self.version, 0, 1)
        self.iters = W.QSpinBox()
        self.iters.setRange(1, 20000)
        self.iters.setValue(400)
        self.iters.setSuffix(' iteration')
        grid.addWidget(self.iters, 0, 2)
        self.envs = W.QSpinBox()
        self.envs.setRange(1, 8192)
        self.envs.setValue(4096)
        self.envs.setSuffix(' 환경')
        grid.addWidget(self.envs, 0, 3)
        self.resume = W.QCheckBox('이어서 학습')
        self.resume.setChecked(True)
        grid.addWidget(self.resume, 0, 4)
        self.checkpoint = W.QLineEdit()
        self.checkpoint.setPlaceholderText('비워두면 해당 버전 최신 모델 · 마찰 비교 모델은 직접 선택')
        grid.addWidget(self.checkpoint, 1, 0, 1, 4)
        choose = W.QPushButton('모델 선택')
        choose.clicked.connect(self.choose_checkpoint)
        grid.addWidget(choose, 1, 4)
        self.train_button = W.QPushButton('odm train · 학습 시작')
        self.train_button.clicked.connect(lambda : self.launch_odm('train'))
        grid.addWidget(self.train_button, 2, 0, 1, 2)
        self.play_button = W.QPushButton('odm play · HUD 재생')
        self.play_button.clicked.connect(lambda : self.launch_odm('play'))
        grid.addWidget(self.play_button, 2, 2, 1, 3)
        self.gpu_note = W.QLabel()
        self.gpu_note.setWordWrap(True)
        grid.addWidget(self.gpu_note, 3, 0, 1, 5)
        v.addWidget(controls)
        self.study_label = W.QLabel()
        v.addWidget(self.study_label)
        self.table = W.QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(['실험', '마찰 범위', '상태', '학습 진행'])
        self.table.horizontalHeader().setSectionResizeMode(W.QHeaderView.Stretch)
        self.table.verticalHeader().hide()
        self.table.setEditTriggers(W.QAbstractItemView.NoEditTriggers)
        v.addWidget(self.table, 1)
        self.training_metrics = W.QLabel()
        self.training_metrics.setWordWrap(True)
        v.addWidget(self.training_metrics)
        self.tabs.addTab(page, '학습 · TensorBoard')

    def choose_checkpoint(self):
        (p, _) = W.QFileDialog.getOpenFileName(self, '학습 모델 선택', str(ACTIVE / 'logs/rsl_rl/open_duck_mini_v2_joystick'), 'PyTorch (*.pt)')
        if p:
            self.checkpoint.setText(p)

    def launch_odm(self, action):
        ver = self.version.currentText()
        args = ['bash', str(ACTIVE / 'scripts/odm'), action, ver]
        ck = self.checkpoint.text().strip()
        if ck and (not Path(ck).is_file()):
            self.message.appendPlainText('선택한 체크포인트가 없습니다.')
            return
        if action == 'train':
            args += [str(self.iters.value()), str(self.envs.value())]
            if ck:
                args += ['--resume-from', ck]
            elif self.resume.isChecked():
                args += ['--resume']
        elif ck:
            args += ['--checkpoint', ck]
        self.message.appendPlainText('실행: ' + shlex.join(args))

        def work():
            r = subprocess.run(args, cwd=ACTIVE, capture_output=True, text=True, timeout=45)
            if r.returncode:
                raise RuntimeError(r.stdout + r.stderr)
            return r.stdout
        self.submit('odm ' + action, work)

    def open_tb(self):

        def work():
            subprocess.run(['/usr/bin/python3', str(ROOT / 'scripts/training_monitor.py'), 'ensure'], check=True, capture_output=True, text=True)
            return TB
        self.submit('TensorBoard 준비', work)
        QtGui.QDesktopServices.openUrl(QtCore.QUrl(TB))

    def refresh_study(self):
        try:
            s = json.loads((STUDY / 'study.json').read_text())
            arms = s['arms']
            self.table.setRowCount(len(arms))
            metrics = []
            for (i, a) in enumerate(arms):
                progress = 100 if a['status'] == 'completed' else 0
                p = STUDY / (a['name'] + '.log')
                if p.exists():
                    with p.open('rb') as f:
                        f.seek(max(0, p.stat().st_size - 32000))
                        text = f.read().decode(errors='replace')
                    nums = re.findall('Learning iteration\\s+(\\d+)/(\\d+)', text)
                    if nums and a['status'] == 'running':
                        (current, total) = map(int, nums[-1])
                        start = total - s['iterations_per_arm']
                        progress = max(0, min(100, int(100 * (current - start + 1) / s['iterations_per_arm'])))

                        def last(label):
                            found = re.findall(re.escape(label) + ':\\s*([^\\n]+)', text)
                            return found[-1].strip() if found else '—'
                        metrics = [f"현재 {a['name']}  ·  reward {last('Mean reward')}  ·  episode {last('Mean episode length')}  ·  ETA {last('ETA')}"]
                label = {'running': '학습 중', 'completed': '완료', 'planned': '대기', 'failed': '오류', 'interrupted': '중단'}.get(a['status'], a['status'])
                for (j, v) in enumerate([a['name'], ' ~ '.join(map(str, a['friction'])), label]):
                    self.table.setItem(i, j, W.QTableWidgetItem(v))
                bar = W.QProgressBar()
                bar.setValue(progress)
                self.table.setCellWidget(i, 3, bar)
            ev = s.get('evaluations', [])
            done = sum((e['status'] == 'completed' for e in ev))
            self.study_label.setText(f"조건당 {s['iterations_per_arm']} iteration · {s['environment_count']:,} 환경 · seed {s['seed']}  |  평가 {done}/36")
            self.training_metrics.setText('\n'.join(metrics) or '단계별 학습·평가 상태를 확인하세요. 실기 성능은 별도 검증이 필요합니다.')
        except (OSError, ValueError, KeyError):
            self.study_label.setText('진행 중인 마찰 비교 상태가 없습니다.')
