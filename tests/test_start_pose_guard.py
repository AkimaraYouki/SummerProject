"""Startup guard runs without hardware imports or motor commands."""
import ast
import math
from pathlib import Path
import pytest


def guard():
    path=Path(__file__).parents[1]/'scripts/hw/rl_walk.py'
    tree=ast.parse(path.read_text())
    node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='start_pose_issues')
    ns={'math':math};exec(compile(ast.Module(body=[node],type_ignores=[]),str(path),'exec'),ns)
    return ns['start_pose_issues']


@pytest.mark.parametrize('value',[math.radians(-245),math.radians(365),float('nan'),float('inf')])
def test_out_of_range_or_nonfinite_start_is_rejected(value):
    assert guard()([value],[('hip',5,1,-.5236,1.2217)])


def test_valid_pose_does_not_require_exact_ready():
    assert not guard()([0,.5],[('hip',5,1,-.5236,1.2217),('knee',6,-1,-2.0944,2.0944)])
    assert guard()([0],[('hip',5,1,-.5236,1.2217),('knee',6,-1,-2.0944,2.0944)])


def test_unpowered_start_outside_target_limit_can_recover_to_ready():
    assert not guard()([math.radians(-31.6),math.radians(32.3),math.radians(-46.1)],
                       [('left_yaw',3,-1,-.5236,.5236),('right_yaw',1,-1,-.5236,.5236),
                        ('head_roll',14,-1,-.5236,.5236)])


def test_startup_interpolation_keeps_current_tick_and_moves_monotonically():
    tree=ast.parse((Path(__file__).parents[1]/'scripts/hw/rl_walk.py').read_text())
    f=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='startup_tick_targets')
    ns={'math':math};exec(compile(ast.Module(body=[f],type_ignores=[]),'<ramp>','exec'),ns)
    fn=ns['startup_tick_targets'];start=[2408,1680,2572];goal=[2050,2040,2048]
    assert fn(start,goal,0)==start and fn(start,goal,1)==goal
    rows=[fn(start,goal,i/100) for i in range(101)]
    for k in range(3):
        assert all(min(start[k],goal[k])<=r[k]<=max(start[k],goal[k]) for r in rows)
        direction=1 if goal[k]>=start[k] else -1
        assert all(direction*(b[k]-a[k])>=0 for a,b in zip(rows,rows[1:]))


def test_arm_sets_current_pose_and_gains_before_torque_on():
    tree=ast.parse((Path(__file__).parents[1]/'scripts/hw/rustypot_hwi.py').read_text())
    cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='HWI')
    node=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='arm')
    ns={'IDS':list(range(1,15)),'MODE_CURRENT_POSITION':5};exec(compile(ast.Module(body=[node],type_ignores=[]),'<arm>','exec'),ns)
    events=[]
    class FakeIO:
        def sync_write_torque_enable(self,ids,v):events.append(('torque',list(v)))
        def sync_write_operating_mode(self,*_):events.append(('mode',))
        def sync_write_current_limit(self,*_):events.append(('current_limit',))
        def sync_read_present_position(self,*_):events.append(('read_position',));return [1234,2345]*7
        def sync_write_goal_position(self,ids,v):events.append(('goal',list(v)))
    class Fake:
        io=FakeIO();current_limit=700
        def _apply_vel_limit(self):events.append(('velocity_limit',))
        def _apply_head_gains(self):events.append(('head_gains',))
        def _apply_leg_gains(self):events.append(('leg_gains',))
    ns['arm'](Fake())
    assert events[-1]==('torque',[1]*14)
    assert events[-2]==('goal',[1234,2345]*7)
    assert events.index(('leg_gains',))<events.index(('torque',[1]*14))
    events.clear()
    obj=Fake();obj.io.sync_read_present_position=lambda ids:[]
    with pytest.raises(RuntimeError):ns['arm'](obj)
    assert ('torque',[1]*14) not in events


def test_policy_shape_is_checked_before_any_hardware_start():
    import types
    tree=ast.parse((Path(__file__).parents[1]/'scripts/hw/rl_walk.py').read_text())
    f=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='validate_policy_shape')
    ns={};exec(compile(ast.Module(body=[f],type_ignores=[]),'<shape>','exec'),ns)
    def session(inputs,outputs):return types.SimpleNamespace(get_inputs=lambda:[types.SimpleNamespace(shape=[1,inputs])],get_outputs=lambda:[types.SimpleNamespace(shape=[1,outputs])])
    ns['validate_policy_shape'](session(107,14))
    for inp,out in [(16,14),(107,10)]:
        with pytest.raises(ValueError):ns['validate_policy_shape'](session(inp,out))


def test_hold_preserves_actual_ticks_even_outside_policy_limits():
    import types
    tree=ast.parse((Path(__file__).parents[1]/'scripts/hw/rustypot_hwi.py').read_text())
    cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='HWI')
    f=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='hold_here')
    ns={'IDS':[1,2],'NAMES':['a','b'],'rad_of':lambda n,p:p}
    exec(compile(ast.Module(body=[f],type_ignores=[]),'<hold>','exec'),ns)
    sent=[];io=types.SimpleNamespace(sync_read_present_position=lambda ids:[2408,1680],sync_write_goal_position=lambda ids,v:sent.append(list(v)))
    assert ns['hold_here'](types.SimpleNamespace(io=io))==[2408,1680]
    assert sent==[[2408,1680]]
