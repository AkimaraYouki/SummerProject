"""Test native UI gating without opening motors, SSH or desktop windows."""
import json
import os
from pathlib import Path
import subprocess
import sys
import importlib.util

ROOT=Path(__file__).resolve().parents[1]


def test_tensorboard_includes_current_comparable_runs(tmp_path):
    p=ROOT/'scripts/training_monitor.py'
    spec=importlib.util.spec_from_file_location('monitor_test',p);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    logs=tmp_path/'logs';logs.mkdir()
    for n in ['2026_imitation_v25','2026_imitation_v92','2026_friction_control','unrelated']:(logs/n).mkdir()
    farm=tmp_path/'farm'
    assert m.refresh_links(logs,farm)==2
    assert m.refresh_links(logs,farm)==2
    assert sorted(x.name for x in farm.iterdir())==['2026_friction_control','2026_imitation_v92']


def test_ui_has_one_operations_screen_and_explicit_run_without_extra_gates():
    code=r'''
import importlib.util,json
from PyQt5 import QtWidgets
spec=importlib.util.spec_from_file_location('gui',GUI_PATH);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
state={'mode':'READY','link_ok':True,'pad_connected':True,'command':[0,0,0],'receiver':{'status':{'mode':'BENCH'}}}
m.read_status=lambda:state
app=QtWidgets.QApplication([]);w=m.Window(offline=True);w.show();app.processEvents()
assert w.run_button.isEnabled()
for name in ('confirm','continuous','duration','arm_button'):assert not hasattr(w,name)
assert not w.findChildren(QtWidgets.QTabWidget)
assert all('START' not in b.text() and '일시정지' not in b.text() for b in w.findChildren(QtWidgets.QPushButton) if b.isVisible())
actions=[];jobs=[];m.operator_request=lambda action,**kw:actions.append(action)
w.submit=lambda name,fn:jobs.append((name,fn))
w.start_robot();assert actions==['reset'] and jobs[-1][0]=='실행'
w.release_robot();assert actions[-1]=='estop' and jobs[-1][0]=='RE'
w.show_measurement();d=w.measurement_dialog;d.hide();w.show_measurement();assert w.measurement_dialog is d;d.hide()
w.close();print('One-screen operations; no SSH or motors')
'''.replace('GUI_PATH',repr(str(ROOT/'tools/duck_gui.py')))
    env=dict(os.environ,QT_QPA_PLATFORM='offscreen',PATH='/usr/bin:/bin')
    for key in ('PYTHONHOME','PYTHONPATH','LD_LIBRARY_PATH'):env.pop(key,None)
    r=subprocess.run(['/usr/bin/python3','-c',code],env=env,text=True,capture_output=True,timeout=15)
    assert r.returncode==0,r.stdout+r.stderr


def test_joint_fk_and_missing_measurements(tmp_path):
    code=r'''
import sys,math,tempfile
from pathlib import Path
sys.path.insert(0,TOOLS_PATH)
from joint_view import Kinematics,JointPanel
from PyQt5 import QtWidgets
from concurrent.futures import ThreadPoolExecutor
with tempfile.TemporaryDirectory() as d:
 p=Path(d)/'robot.urdf';p.write_text('<robot name="test"><joint name="turn" type="revolute"><parent link="base"/><child link="arm"/><axis xyz="0 0 1"/></joint><joint name="end" type="fixed"><parent link="arm"/><child link="tip"/><origin xyz="1 0 0"/></joint></robot>')
 model=Kinematics(p);points,_=model.positions({'turn':math.pi/2})
 assert abs(points['tip'][0])<1e-8 and abs(points['tip'][1]-1)<1e-8
app=QtWidgets.QApplication([]);pool=ThreadPoolExecutor(1);w=JointPanel(pool)
data={'position':[0.0]*14,'goal':[0.1]*14,'velocity':[0]*14}
w.show_frame(data,1,'test')
assert w.table.item(5,1).text()=='고정 가정' and w.table.item(5,4).text()=='—'
assert w.table.item(3,1).text()=='실측'
w.update_status({'mode':'BENCH'},True);w.tick();assert w.pose.data is None
assert w.table.item(3,2).text()=='—'
w.close();pool.shutdown()
'''.replace('TOOLS_PATH',repr(str(ROOT/'tools')))
    env=dict(os.environ,QT_QPA_PLATFORM='offscreen')
    for key in ('PYTHONHOME','PYTHONPATH','LD_LIBRARY_PATH'):env.pop(key,None)
    r=subprocess.run(['/usr/bin/python3','-c',code],env=env,capture_output=True,text=True,timeout=15)
    assert r.returncode==0,r.stdout+r.stderr


def test_odm_foreground_preserves_frozen_checkpoint_and_budget(tmp_path):
    # Stub the heavy launcher; verify real shell argument forwarding without
    # creating a GPU process, training, browser or service.
    home=tmp_path/'home';project=tmp_path/'project';bin_dir=tmp_path/'bin'
    (home/'.odm-tools/bin').mkdir(parents=True);(project/'scripts').mkdir(parents=True);bin_dir.mkdir()
    stub=home/'.odm-tools/bin/python';stub.write_text('#!/bin/sh\nexit 0\n');stub.chmod(0o755)
    (project/'scripts/training_monitor.py').write_text('print("TensorBoard requested")\n')
    pgrep=bin_dir/'pgrep';pgrep.write_text('#!/bin/sh\nexit 1\n');pgrep.chmod(0o755)
    launcher=tmp_path/'isaaclab.sh'
    launcher.write_text('#!/usr/bin/python3\nimport json,os,sys\nopen(os.environ["ODM_TEST_ARGS"],"w").write(json.dumps(sys.argv[1:]))\n');launcher.chmod(0o755)
    ck=tmp_path/'frozen_run/model_2999.pt';ck.parent.mkdir();ck.touch();out=tmp_path/'args.json'
    env=dict(os.environ,HOME=str(home),PATH=str(bin_dir)+':/usr/bin:/bin',ODM_PROJECT=str(project),ODM_ISAACLAB_SH=str(launcher),ODM_TEST_ARGS=str(out))
    for key in ('PYTHONHOME','PYTHONPATH','LD_LIBRARY_PATH'):env.pop(key,None)
    r=subprocess.run(['bash',str(ROOT/'scripts/odm'),'train','v92','400','4096','--foreground','--resume-from',str(ck),'--seed','42','--run_name','friction_probe'],env=env,capture_output=True,text=True,timeout=15)
    assert r.returncode==0,r.stdout+r.stderr
    args=json.loads(out.read_text())
    for flag,value in [('--max_iterations','400'),('--num_envs','4096'),('--load_run','frozen_run'),('--checkpoint','model_2999.pt'),('--seed','42')]:assert args[args.index(flag)+1]==value
    assert '--resume' in args and 'TensorBoard requested' in r.stdout
    assert args[-2:]==['--run_name','friction_probe']


def test_color_urdf_preserves_cad_and_corrects_only_trunk(tmp_path):
    import xml.etree.ElementTree as ET
    source=ROOT/'robot_color/robot.urdf';before=source.read_bytes()
    spec=importlib.util.spec_from_file_location('color_mass',ROOT/'scripts/setup/prepare_color_urdf.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    dest=tmp_path/'robot_m2894.urdf';meta=m.prepare(source,dest)
    a=ET.fromstring(before);b=ET.parse(dest).getroot()
    assert abs(sum(float(x.get('value')) for x in b.findall('.//mass'))-2.894)<1e-9
    assert source.read_bytes()==before
    assert abs(meta['added_trunk_mass_kg']-.142207995)<1e-9
    assert [ET.tostring(j) for j in a.findall('joint')]==[ET.tostring(j) for j in b.findall('joint')]
    for old,new in zip(a.findall('link'),b.findall('link')):
        assert [ET.tostring(v) for v in old.findall('visual')]==[ET.tostring(v) for v in new.findall('visual')]
        if old.get('name')!='trunk_assembly':assert ET.tostring(old)==ET.tostring(new)
    for visual in a.findall('.//visual'):
        assert (source.parent/'assets'/Path(visual.find('geometry/mesh').get('filename')).name).is_file()
