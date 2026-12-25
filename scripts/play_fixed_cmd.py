"""play.py with the velocity command PINNED instead of randomly resampled.

rsl_rl's play.py drives the env's own command sampler, so the robot is
constantly switching between forward/backward/lateral/turn targets and you
cannot tell from the video which one it is currently reacting to. For judging
"does it walk forward", pin the command.
"""
import argparse
import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'hw'))
from ops_runtime import CommandTimeline, SessionLog, file_identity
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--checkpoint", type=str, required=True)
parser.add_argument("--checkpoint-back", help="후진 전용 v90 체크포인트. 뒤로 조종할 때 자동 전환")
parser.add_argument("--task", type=str, required=True)
parser.add_argument("--num_envs", type=int, default=1)
parser.add_argument("--seed", type=int, help="시뮬레이션 난수 시드")
parser.add_argument("--command-session", help="desktop/robot samples.jsonl command trace")
parser.add_argument("--command-offset", type=float, default=0.0)
parser.add_argument("--ops-log-root", help="record raw policy observations/actions for sim2real")
parser.add_argument("--session-tag", default="")
parser.add_argument('--urdf', help='원본 URDF 직접 가져오기. 메시·색·관절·질량을 이 파일에서 읽습니다.')
# 기본 뷰어는 (7.5, 7.5, 7.5) 에서 원점을 본다. 이 로봇은 키가 14 cm 라 점으로만
# 보이고, 녹화하면 빈 바닥만 찍힌다. --cam 은 로봇을 따라다니는 근접 시점이다.
parser.add_argument("--cam", type=float, nargs=3, default=None,
                    metavar=("X", "Y", "Z"),
                    help="로봇 기준 카메라 위치 [m]. 예: --cam 0.6 0.6 0.35")
parser.add_argument("--cmd_x", type=float, default=0.15)
parser.add_argument("--cmd_y", type=float, default=0.0)
parser.add_argument("--cmd_yaw", type=float, default=0.0)
parser.add_argument("--seconds", type=float, default=1e9,
                    help="재생 길이 [**시뮬 시간** 초]. --hold 와 같은 단위다")
parser.add_argument("--cycle", action="store_true",
                    help="정지/전진/후진/좌/우/회전을 --hold 초씩 순환한다")
parser.add_argument("--hold", type=float, default=8.0, help="--cycle에서 명령 하나를 유지할 초")
parser.add_argument("--six-directions", action="store_true", help="전후·좌우·양방향 회전을 순서대로 재생")
parser.add_argument("--lead-in", type=float, default=0.0, help="명령 순환 전 정지 자세 유지 시간 [초]")
parser.add_argument("--overlay", action="store_true", help="path frame·레퍼런스 접지·명령·자기충돌을 3D로 겹쳐 그린다")
parser.add_argument("--ghost", action="store_true",
                    help="레퍼런스 관절각을 입힌 로봇을 옆에 함께 띄운다 (meshcat 방식)")
parser.add_argument("--ghost_offset", type=float, default=0.30, help="고스트를 y로 띄울 거리 (m). 0이면 겹쳐 그린다")
parser.add_argument("--ghost_opacity", type=float, default=0.35, help="고스트 불투명도 (1.0이면 불투명)")
parser.add_argument("--hud", action="store_true", help="뷰포트 우상단에 명령·실제속도·관절오차 HUD를 띄운다")
parser.add_argument("--selfcol_thresh", type=float, default=0.085,
                    help="다리-몸통 링크 원점 거리가 이 값 아래면 빨간 구 표시 (m)")
parser.add_argument("--joystick", nargs="?", const="/dev/input/js0", default=None,
                    metavar="DEV",
                    help="Xbox 패드로 실시간 조종한다 (기본 장치 /dev/input/js0). "
                         "--cycle 보다 우선한다")
parser.add_argument("--smooth", type=float, default=None, metavar="ALPHA",
                    help="몸통 떨림 억제 — 액션에 1차 저역통과를 건다 (0~0.9). "
                         "50 Hz 기준 -3 dB: 0.3->11 Hz, 0.5->5.8 Hz, 0.7->2.9 Hz, 0.8->1.8 Hz. "
                         "보행이 1.85 Hz 라 0.8 은 이미 보행보다 낮다 — 0.5~0.7 이 상한")
parser.add_argument("--cmd-udp", type=str, default=None, metavar="HOST:PORT",
                    help="이 창에서 만드는 명령(vx,vy,yaw)을 UDP 로 실기에 같이 보낸다. "
                         "예: --cmd-udp 192.168.137.7:9999 . 조이스틱이든 --cycle 이든 "
                         "화면의 로봇이 받는 것과 **똑같은 값**이 나간다 — 심과 실기를 "
                         "같은 입력으로 나란히 보려는 것. 잿슨 쪽은 rl_walk.py 의 "
                         "--cmd-udp-port 로 받는다. 패킷이 끊기면 실기는 자동으로 "
                         "정지 명령으로 떨어진다(잿슨 쪽 워치독).")
parser.add_argument("--cmd-listen", type=int, default=None, metavar="PORT",
                    help="UDP 로 명령(vx,vy,yaw)을 **받는다**. scripts/console.py 가 "
                         "키보드(WASD/QE)로 보낸다. --joystick / --cycle 보다 우선순위가 "
                         "낮아 셋 중 하나만 쓰는 것이 맞다. 0.5 초 안 오면 정지로 떨어진다.")
parser.add_argument("--telem", type=str, default=None, metavar="HOST:PORT",
                    help="로봇 상태를 JSON 으로 UDP 송신한다 (약 20 Hz). console.py 의 "
                         "대시보드가 받는다. 예: --telem 127.0.0.1:9998")
parser.add_argument("--record", type=str, default=None, metavar="DIR",
                    help="6방향 순환을 mp4 로 녹화한다. 이 디렉터리에 저장한다. "
                         "헤드리스에서도 되며 --enable_cameras 를 자동으로 켠다. "
                         "--cycle 과 함께 쓰는 것을 전제로 한다 (명령마다 --hold 초).")
parser.add_argument("--track-csv", type=str, default=None, metavar="PATH",
                    help="관절추종 로그를 CSV 로 남긴다 (열 이름은 실기 rl_walk_log.csv 와 동일). "
                         "scripts/diag/track_stats.py 로 실기와 같은 자로 비교한다")
parser.add_argument("--terrain", type=str, default="plane",
                    help="평지 대신 다른 지형에서 재생한다. 목록은 "
                         "open_duck_mini_isaaclab/terrains.py 의 TERRAIN_CHOICES. "
                         "학습은 전부 평지에서 했으므로 제로샷이다")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
if args_cli.six_directions:
    args_cli.cycle = True
if args_cli.lead_in < 0:
    parser.error("--lead-in 은 0 이상이어야 합니다.")
if args_cli.joystick:
    args_cli.cycle = False
# 녹화는 오프스크린 렌더가 필요하다. RecordVideo 가 rgb_array 를 요구하고,
# 그건 카메라 확장이 켜져 있어야 동작한다 (헤드리스에서도 마찬가지).
if args_cli.record:
    args_cli.enable_cameras = True
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import math  # noqa: E402
import time  # noqa: E402
import torch  # noqa: E402
import gymnasium as gym  # noqa: E402
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR  # noqa: E402
from open_duck_mini_isaaclab.agents.rsl_rl_compat import (  # noqa: E402
    build_runner,
    load_checkpoint,
)
from open_duck_mini_isaaclab.tasks.task_registry import (  # noqa: E402
    env_cfg_for,
    runner_cfg_for,
)
import open_duck_mini_isaaclab.tasks  # noqa: E402, F401


from open_duck_mini_isaaclab.joint_order import (  # noqa: E402
    ACTUATOR_JOINT_NAMES, ACT_LEG_JOINT_IDX, LEG_MIRROR_PAIRS, REF_LEG_JOINT_IDX,
    READY_BASE_HEIGHT,
)
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402
import isaaclab.utils.math as math_utils  # noqa: E402
from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg  # noqa: E402
import isaaclab.sim as sim_utils  # noqa: E402

env_cfg = env_cfg_for(args_cli.task)
env_cfg.scene.num_envs = args_cli.num_envs
if args_cli.seed is not None:
    env_cfg.seed = args_cli.seed

if args_cli.urdf:
    # Isaac internally converts URDF to USD; use the original URDF as the
    # source and keep this conversion/cache within the existing play process.
    # HUD, task, actuator model and camera continue to use the usual odm path.
    from pathlib import Path
    import importlib.util
    import xml.etree.ElementTree as ET
    from isaaclab.sim.converters import UrdfConverter, UrdfConverterCfg
    from pxr import Usd
    source = Path(args_cli.urdf).resolve()
    if not source.is_file():
        raise SystemExit(f'URDF가 없습니다: {source}')
    tree = ET.parse(source).getroot()
    supplied = {j.get('name') for j in tree.findall('joint') if j.get('type') != 'fixed'}
    if supplied != set(ACTUATOR_JOINT_NAMES):
        raise SystemExit('URDF 관절 이름이 정책의 14축과 다릅니다.')
    converter = UrdfConverter(UrdfConverterCfg(
        asset_path=str(source), usd_dir=str(source.parent/'usd'), usd_file_name='robot.usd',
        fix_base=False, merge_fixed_joints=True,
        joint_drive=UrdfConverterCfg.JointDriveCfg(
            gains=UrdfConverterCfg.JointDriveCfg.PDGainsCfg(stiffness=37.65,damping=1.352),
            target_type='position')))
    # Some Isaac importer versions drop URDF material colors on STL. Restore
    # those exact URDF colors to the converter's visual library, if needed.
    color_script = Path(__file__).parent/'setup/inject_materials.py'
    spec = importlib.util.spec_from_file_location('urdf_appearance', color_script)
    color_module = importlib.util.module_from_spec(spec);spec.loader.exec_module(color_module)
    colors = color_module.urdf_colors(source)
    for layer in (source.parent/'usd/configuration').glob('*_base.usd'):
        stage = Usd.Stage.Open(str(layer))
        hit,missing = color_module.inject(stage,colors)
        stage.GetRootLayer().Save()
        print(f'[URDF] 시각 색 {hit}개 · 미대응 {len(missing)}개',flush=True)
    env_cfg.robot.spawn.usd_path = converter.usd_path
    env_cfg.robot.spawn.visual_material = None
    mass = sum(float(m.get('value')) for m in tree.findall('.//mass'))
    print(f'[URDF] 원본 직접 가져오기: {source} · CAD 질량 {mass:.6f} kg',flush=True)

if args_cli.smooth is not None:
    if not 0.0 <= args_cli.smooth < 1.0:
        raise SystemExit(f"--smooth 는 0 이상 1 미만이어야 한다: {args_cli.smooth}")
    env_cfg.action_lowpass_alpha = args_cli.smooth
    # 정지용 alpha 도 같이 덮는다. v37 에서 분리된 뒤로 v39·v40 은 정지 alpha 가
    # 0.0 이라, 이걸 빼먹으면 정작 떨림을 보려는 정지 구간에 필터가 안 걸린다.
    env_cfg.action_lowpass_alpha_standstill = args_cli.smooth
    import math as _m
    # 1차 EMA 의 -3 dB 차단주파수: fc = fs/(2*pi) * acos(1 - (1-a)^2/(2a))
    _a, _fs = args_cli.smooth, 1.0 / (env_cfg.sim.dt * env_cfg.decimation)
    if _a > 0.0:
        _c = 1.0 - (1.0 - _a) ** 2 / (2.0 * _a)
        _fc = _fs / (2 * _m.pi) * _m.acos(max(-1.0, min(1.0, _c)))
        print(f"[play] 액션 저역통과 alpha={_a} → 차단 약 {_fc:.1f} Hz "
              f"(제어 {_fs:.0f} Hz, 보행 1.85 Hz)", flush=True)
        print("[play] ⚠️ 학습 때는 꺼져 있던 필터다. 위상 지연으로 접지 타이밍이 밀릴 수 있다",
              flush=True)

if args_cli.terrain != "plane":
    from open_duck_mini_isaaclab.terrains import TERRAIN_CHOICES, apply_terrain  # noqa: E402

    if args_cli.terrain not in TERRAIN_CHOICES:
        raise SystemExit(f"모르는 지형: {args_cli.terrain}\n"
                         + "\n".join(f"  {k:14} {v}" for k, v in TERRAIN_CHOICES.items()))
    apply_terrain(env_cfg, args_cli.terrain)
    print(f"[play] 지형: {args_cli.terrain} — {TERRAIN_CHOICES[args_cli.terrain]}", flush=True)
    print("[play] ⚠️ 학습은 전부 평지에서 했다. 지형을 보는 관측도 없다 (제로샷)", flush=True)

if args_cli.cam is not None:
    # asset_root 기준이라 로봇이 걸어가도 시점이 따라간다.
    env_cfg.viewer.origin_type = "asset_root"
    env_cfg.viewer.asset_name = "robot"
    env_cfg.viewer.eye = tuple(args_cli.cam)
    env_cfg.viewer.lookat = (0.0, 0.0, 0.08)
# 재생에는 외란을 항상 끈다. push_robot은 5~10초마다 ±1 m/s로 몸통을 밀어서
# 학습 때는 강건성을 주지만, 눈으로 보행을 판단할 때는 정책의 문제인지 외력
# 때문인지 구분할 수 없게 만든다.
env_cfg.events.push_robot = None
print("[play] 외란(push_robot) 비활성화", flush=True)
# 조이스틱으로 몰 때는 20초마다 원점으로 되돌아가면 조종이 끊긴다.
# 시간 초과(time_out)만 사실상 없애고, 넘어짐/뒤집힘 종료는 그대로 둔다 —
# 그것까지 끄면 쓰러진 채로 영영 누워 있게 된다.
if args_cli.joystick or args_cli.six_directions:
    env_cfg.episode_length_s = 1.0e9
    print("[play] 연속 재생: 시간 초과 리셋 해제 (넘어지면 리셋은 유지)", flush=True)
# ── 레퍼런스 고스트 ─────────────────────────────────────────────────────
# 구/정육면체 마커로는 "레퍼런스가 어떤 자세를 원하는지"가 안 보인다.
# reference_motion_generator의 meshcat 재생처럼, 레퍼런스 관절각을 그대로
# 입힌 로봇을 한 대 더 띄워 옆에 나란히 세운다. 겹쳐 놓으면 z-fighting으로
# 지저분해지므로 y로 --ghost_offset 만큼 띄운다.
if args_cli.ghost:
    from open_duck_mini_isaaclab.robot_cfg import OPEN_DUCK_MINI_V2_CFG
    _g = OPEN_DUCK_MINI_V2_CFG.replace(prim_path="/World/envs/env_.*/RefGhost")
    _g.spawn.articulation_props.enabled_self_collisions = False
    # 표시용이므로 물리 개입을 최대한 뺀다. 중력만 껐을 때는 지면 충돌이
    # 남아 PhysX가 매 스텝 밀어내면서 고스트가 퉁퉁 튀었다. 충돌을 끄고
    # 액추에이터도 비워야 PD 제어가 우리가 써 넣는 자세와 싸우지 않는다.
    # (kinematic_enabled는 articulation 루트에 쓸 수 없어 생성이 실패한다.)
    _g.spawn.rigid_props.disable_gravity = True
    if _g.spawn.collision_props is None:
        _g.spawn.collision_props = sim_utils.CollisionPropertiesCfg()
    _g.spawn.collision_props.collision_enabled = False
    # 액추에이터를 비우면 관절이 완전히 자유가 되어 더 심하게 흔들린다.
    # 자세를 써 넣는 주기는 0.02 s인데 물리는 그 사이 10번 적분하므로,
    # 그 구간을 붙잡아 줄 구동이 없으면 관절이 제멋대로 낭창거린다.
    # 대신 아주 뻣뻣한 PD로 레퍼런스를 따라가게 한다 -- 충돌도 중력도 없으니
    # 사실상 정확히 추종하면서 움직임은 부드럽다.
    import copy as _copy
    for _k in list(_g.actuators.keys()):
        _a = _copy.deepcopy(_g.actuators[_k])
        _a.stiffness = 2000.0
        _a.damping = 100.0
        if hasattr(_a, "effort_limit_sim"):
            _a.effort_limit_sim = 1.0e6
        if hasattr(_a, "velocity_limit_sim"):
            _a.velocity_limit_sim = 1.0e6
        _g.actuators[_k] = _a
    # 반투명 머티리얼은 spawn 단계에서 지정한다. 생성 후 스테이지를 훑어
    # 바인딩하려 했더니 0개가 잡혔는데, 로봇 USD가 instanceable 참조라
    # Traverse()가 내부 메시로 들어가지 못하기 때문이다.
    if args_cli.ghost_opacity < 1.0:
        _g.spawn.visual_material = sim_utils.PreviewSurfaceCfg(
            diffuse_color=(0.35, 0.75, 1.0),
            opacity=args_cli.ghost_opacity,
            roughness=0.6,
        )
    env_cfg.scene.ref_ghost = _g

CYCLE = [
    ("STOP",  0.00,  0.00, 0.0),
    ("FWD ",  0.15,  0.00, 0.0),
    ("BACK", -0.15,  0.00, 0.0),
    ("LEFT",    0.00,  0.20, 0.0),
    ("RIGHT",    0.00, -0.20, 0.0),
    ("TURN",  0.00,  0.00, 1.0),
]
if args_cli.six_directions:
    CYCLE = [*CYCLE[1:-1], ("CCW", 0.0, 0.0, 1.0), ("CW", 0.0, 0.0, -1.0)]

env = gym.make(args_cli.task, cfg=env_cfg,
               render_mode="rgb_array" if args_cli.record else None)

# --cycle 은 **시뮬 시간** 기준(--hold 초씩)인데 --seconds 가 짧으면 뒷 방향이
# 통째로 잘린다. 2026-08-20 에 실제로 그랬다 — 50 초를 줬는데 녹화가 21 초에서
# 끊겨 STOP/전진/후진 일부만 담겼다. 필요한 길이를 여기서 계산해 늘린다.
if args_cli.cycle:
    _need = args_cli.lead_in + len(CYCLE) * args_cli.hold
    if args_cli.seconds < _need:
        print(f"[play] --seconds {args_cli.seconds:.0f} 로는 {len(CYCLE)} 방향을 "
              f"다 담지 못한다 -> {_need:.0f} 초로 늘린다", flush=True)
        args_cli.seconds = _need

if args_cli.record:
    import os as _os
    _os.makedirs(args_cli.record, exist_ok=True)
    if args_cli.six_directions:
        from isaacsim.core.utils.stage import get_current_stage
        from pxr import UsdLux

        light = UsdLux.DomeLight.Get(get_current_stage(), "/World/Light")
        if light:
            light.GetIntensityAttr().Set(800.0)
    # 한 번에 끊김 없이 전 구간을 담는다. step_trigger 를 0 스텝에만 걸고
    # video_length 를 넉넉히 줘서 --seconds 만큼 통째로 녹화한다.
    _control_dt = env_cfg.sim.dt * env_cfg.decimation
    _len = round(args_cli.seconds / _control_dt) + 10
    env = gym.wrappers.RecordVideo(
        env, video_folder=args_cli.record, step_trigger=lambda i: i == 0,
        video_length=_len, fps=round(1 / _control_dt), disable_logger=True)
    print(f"[play] 녹화 -> {args_cli.record}  ({_len} 프레임)", flush=True)

agent_cfg = runner_cfg_for(args_cli.task)
env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
runner = build_runner(env, agent_cfg)
load_checkpoint(runner, args_cli.checkpoint)
policy = runner.get_inference_policy(device=env.unwrapped.device)
back_policy = None
using_back = False
joystick_x_range = env_cfg.lin_vel_x_range
if args_cli.checkpoint_back:
    back_task = "Isaac-OpenDuckMini-Joystick-V90-v0"
    back_cfg = env_cfg_for(back_task)
    joystick_x_range = (back_cfg.lin_vel_x_range[0], joystick_x_range[1])
    back_runner = build_runner(env, runner_cfg_for(back_task))
    load_checkpoint(back_runner, args_cli.checkpoint_back)
    back_policy = back_runner.get_inference_policy(device=env.unwrapped.device)
u = env.unwrapped
# 이 스크립트는 명령을 직접 고정한다. heading 명령이 그것을 덮어쓰지
# 않도록 끈다 (2026-08-25, 이것 때문에 v78/v81 측정이 오염됐다).
if hasattr(u, "pin_commands"):
    u.pin_commands()
dt = u.step_dt
if not args_cli.joystick:
    print(f"[play] cmd pinned to ({args_cli.cmd_x:+.2f}, {args_cli.cmd_y:+.2f}, {args_cli.cmd_yaw:+.2f})", flush=True)

# 순환 모드용 명령 목록. gait_compare.py의 조건과 같은 값이라 영상과 측정치를
# 직접 대응시켜 볼 수 있다.

# ── 오버레이 마커 ────────────────────────────────────────────────────────
# path frame은 명령 속도를 적분한 "가야 할 곳"이라 숫자로만 보면 감이 안 온다.
# 로봇과 나란히 그려두면 얼마나 벌어졌는지가 바로 보인다.
markers = None
_HAS_PATH = bool(getattr(env_cfg, "use_path_frame", False))
if args_cli.overlay:
    markers = {
        # 레퍼런스가 "딛으라"는 발 = 초록 원반(발자국 패드)
        "ref_stance": VisualizationMarkers(VisualizationMarkersCfg(
            prim_path="/Visuals/ref_stance",
            markers={"m": sim_utils.CylinderCfg(
                radius=0.035, height=0.004, axis="Z",
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.15, 0.9, 0.3)))},
        )),
        # 레퍼런스가 "들라"는 발 = 빨간 원뿔(위로 들어올리라는 뜻)
        "ref_swing": VisualizationMarkers(VisualizationMarkersCfg(
            prim_path="/Visuals/ref_swing",
            markers={"m": sim_utils.ConeCfg(
                radius=0.022, height=0.05, axis="Z",
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 0.25, 0.2)))},
        )),
        # 명령 방향 = 파란 정육면체. 위치로만 표현하므로 회전 오류가 없다
        # (처음엔 arrow_x.usd를 썼는데 에셋 기본 축이 달라 몸통을 관통하는
        #  지느러미처럼 그려졌다).
        "cmd": VisualizationMarkers(VisualizationMarkersCfg(
            prim_path="/Visuals/cmd_dir",
            markers={"m": sim_utils.CuboidCfg(
                size=(0.035, 0.035, 0.035),
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.2, 0.5, 1.0)))},
        )),
        # 레퍼런스가 발을 놓아야 할 위치 = 노란 원반. 실제 발과 얼마나
        # 어긋나는지가 곧 관절 추종 오차의 공간적 표현이다.
        "ref_foot": VisualizationMarkers(VisualizationMarkersCfg(
            prim_path="/Visuals/ref_foot",
            markers={"m": sim_utils.CylinderCfg(
                radius=0.030, height=0.003, axis="Z",
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 0.85, 0.1)))},
        )),
    }
    # path frame 마커는 그 기능을 쓰는 정책일 때만 만든다. 만들어두고
    # visualize()를 안 하면 원점에 그대로 렌더돼 "좌표축이 grid에 붙어있는"
    # 것처럼 보인다.
    if _HAS_PATH:
        markers["path"] = VisualizationMarkers(VisualizationMarkersCfg(
            prim_path="/Visuals/path_frame",
            markers={"frame": sim_utils.UsdFileCfg(
                usd_path=f"{ISAAC_NUCLEUS_DIR}/Props/UIElements/frame_prim.usd",
                scale=(0.22, 0.22, 0.22))},
        ))
    print(f"[play] 오버레이: 초록원반=레퍼런스 딛기 · 빨간원뿔=레퍼런스 들기 · "
          f"파란정육면체=명령방향 · 노란원반=레퍼런스 발 목표위치"
          f"{' · 좌표축=path frame' if _HAS_PATH else ' (path frame 없음: 이 정책은 미사용)'}", flush=True)

# 다리-몸통 근접 판정용 인덱스. 접촉력이 아니라 링크 원점 간 거리를 쓰므로
# 임계값은 형상에 따라 보정이 필요하다 -- 그래서 실측 최소거리를 주기적으로
# 출력해서 --selfcol_thresh를 정할 수 있게 했다.
_TRUNK_ID, _ = env.unwrapped._robot.find_bodies(["trunk_assembly"], preserve_order=True)
_LEG_IDS, _LEG_NAMES = env.unwrapped._robot.find_bodies(
    ["knee_and_ankle_assembly.*", "hip_roll_assembly.*"], preserve_order=True)
_selfcol_min = 9.9

# 레퍼런스 발자국 = 레퍼런스 관절각을 순기구학으로 풀어 얻은 발 위치.
# 지금까지의 오버레이는 *실제* 발 위치에 색만 칠해 "언제 드는지"만 보여줬을
# 뿐, "어디에 내딛어야 하는지"는 보여주지 못했다. 베이스 프레임 기준으로
# 계산한 뒤 로봇의 실제 몸통 자세로 옮기면 목표 발 위치가 그대로 나온다.
_fk = None
if args_cli.overlay:
    try:
        import os, sys as _sys
        _sys.path.insert(0, os.path.join(os.getcwd(), "scripts"))
        from leg_fk import foot_in_trunk as _fk
        print("[play] 레퍼런스 발자국 FK 활성 (leg_fk, pinocchio 대비 0.01 mm)", flush=True)
    except Exception as e:
        print(f"[play] FK 비활성: {type(e).__name__} {e}", flush=True)


def _ref_foot_world():
    """레퍼런스 관절각 -> 로봇 루트 기준 발 위치 -> 월드 좌표. [1,2,3] 또는 None.

    Isaac Sim의 파이썬에서는 pinocchio 임포트가 실패하므로(libhpp-fcl가 번들
    Assimp와 심볼 충돌) URDF 변환을 박아둔 scripts/leg_fk.py를 쓴다.
    """
    if _fk is None:
        return None
    import math as _mt
    ref = u._current_reference_motion[0, 0:14].detach().cpu().numpy()
    ja = {nm: float(ref[i]) for i, nm in enumerate(ACTUATOR_JOINT_NAMES)}
    rel = _fk(ja)
    yaw = math_utils.euler_xyz_from_quat(u._robot.data.root_quat_w)[2][0].item()
    c, sn = _mt.cos(yaw), _mt.sin(yaw)
    base = u._robot.data.root_pos_w[0].detach().cpu().numpy()
    out = []
    for side in ("left", "right"):
        r = rel[side]
        out.append([base[0] + c * r[0] - sn * r[1], base[1] + sn * r[0] + c * r[1], base[2] + r[2]])
    return torch.tensor([out], device=u.device, dtype=torch.float32)


def _draw_overlay():
    if markers is None:
        return
    global _selfcol_min
    org = u._terrain.env_origins
    # path frame
    if _HAS_PATH:
        pp = torch.cat([u._path_pos + org[:, :2], org[:, 2:3] + 0.02], dim=-1)
        pq = math_utils.quat_from_euler_xyz(
            torch.zeros_like(u._path_yaw), torch.zeros_like(u._path_yaw), u._path_yaw)
        markers["path"].visualize(translations=pp, orientations=pq)
    # 레퍼런스 접지 상태를 실제 발 위치 위에 띄운다
    fp = u._robot.data.body_pos_w[:, u._feet_ids].clone()
    fp[:, :, 2] += 0.07
    ref_c = (u._current_reference_motion[:, 28:30] > 0.5)
    st, sw = fp[ref_c], fp[~ref_c]
    rf = _ref_foot_world()
    if rf is not None:
        markers["ref_foot"].visualize(translations=rf.reshape(-1, 3))
    markers["ref_stance"].visualize(translations=st if st.numel() else fp[:1, 0] * 0 - 100.0)
    markers["ref_swing"].visualize(translations=sw if sw.numel() else fp[:1, 0] * 0 - 100.0)
    # 명령 방향: 로봇 몸통 기준 앞쪽 25 cm. 명령이 0이면 몸통 바로 위에 붙어
    # 있으므로 "정지"도 한눈에 구분된다.
    yaw = math_utils.euler_xyz_from_quat(u._robot.data.root_quat_w)[2]
    cy, sy = torch.cos(yaw), torch.sin(yaw)
    cx_b, cy_b = u._command[:, 0], u._command[:, 1]
    nrm = torch.sqrt(cx_b**2 + cy_b**2).clamp(min=1e-6)
    scale = 0.25 * torch.tanh(nrm * 6.0)
    dx = (cy * cx_b - sy * cy_b) / nrm * scale
    dy = (sy * cx_b + cy * cy_b) / nrm * scale
    tip = u._robot.data.root_pos_w.clone()
    tip[:, 0] += dx
    tip[:, 1] += dy
    tip[:, 2] += 0.10
    markers["cmd"].visualize(translations=tip)

    # 다리-몸통 최소 거리는 로그로만 남긴다. 3D 마커로 띄웠더니 화면을 가릴
    # 만큼 크고, 임계값(링크 원점 간 거리)에 근거도 없었다.
    tp = u._robot.data.body_pos_w[:, _TRUNK_ID]
    lp = u._robot.data.body_pos_w[:, _LEG_IDS]
    _selfcol_min = min(_selfcol_min, float(torch.norm(lp - tp, dim=-1).min()))


# ── 뷰포트 HUD ──────────────────────────────────────────────────────────
# 3D 마커는 "어디가 어긋났는지"를 보여주지만 "얼마나"는 숫자로 봐야 한다.
# 뷰포트 오버레이는 렌더 결과에 포함되므로 WebRTC 스트림에도 그대로 나온다.
_hud = None
_hud_plots = {}
_HIST = 150  # 최근 3초 (0.02 s/step)
_hist = {"vx": [], "vy": [], "yaw": [], "err": [], "pitch": [], "chat": []}

# ── sim2real 진단 상태 ──────────────────────────────────────────────────
# 여기 있는 항목은 전부 **실기 로그(~/rl_walk_log.csv)와 같은 정의**로 잰다.
# 그래야 "시뮬 0.63도 vs 실기 7도" 처럼 같은 자로 비교할 수 있다. 정의가
# 조금이라도 다르면 갭인지 측정 방법 차이인지 못 가린다.
_S2R_WIN = 100                  # 떨림 통계 창 (2 초)
_prev_act = None
_dsign_hist = []                # 액션 변화의 부호 (관절별), 최근 _S2R_WIN 스텝

# HUD 한 줄에 관절 이름을 다 못 넣으므로 줄인다 (L/R + 관절 약자).
_SHORT = [n.replace("left_", "L.").replace("right_", "R.")
           .replace("hip_yaw", "hy").replace("hip_roll", "hr").replace("hip_pitch", "hp")
           .replace("knee", "kn").replace("ankle", "an")
           .replace("neck_pitch", "npi").replace("head_pitch", "hpi")
           .replace("head_yaw", "hya").replace("head_roll", "hro")
          for n in ACTUATOR_JOINT_NAMES]
# 거울 규칙은 joint_order 가 URDF FK 로 확정한 것을 그대로 쓴다 (여기서 재정의하지 않는다).
_SYM_L = torch.tensor([p[0] for p in LEG_MIRROR_PAIRS], dtype=torch.long)
_SYM_R = torch.tensor([p[1] for p in LEG_MIRROR_PAIRS], dtype=torch.long)
_SYM_S = torch.tensor([float(p[2]) for p in LEG_MIRROR_PAIRS])
_SYM_NAME = [ACTUATOR_JOINT_NAMES[p[1]].replace("right_", "") for p in LEG_MIRROR_PAIRS]
if args_cli.hud:
    try:
        import omni.ui as ui
        import omni.kit.viewport.utility as vp_utils
        # 기본 폰트에는 한글 글리프가 없어 네모로 깨진다. 랩PC에 나눔고딕이
        # 설치돼 있으므로 스타일에서 직접 지정한다.
        _FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"
        _fst = {"font_size": 15, "color": 0xFFFFFFFF, "font": _FONT}
        _vp = vp_utils.get_active_viewport_window()
        _frame = _vp.get_frame("odm_hud")
        with _frame:
            with ui.HStack():
                ui.Spacer()
                with ui.VStack(width=ui.Pixel(360)):
                    ui.Spacer(height=8)
                    with ui.ZStack():
                        ui.Rectangle(style={"background_color": 0xB0000000, "border_radius": 6})
                        with ui.VStack(spacing=2):
                            ui.Spacer(height=8)
                            _hud = ui.Label("", style=_fst, alignment=ui.Alignment.LEFT_TOP)
                            ui.Spacer(height=6)
                            for key, lab, col in (
                                ("vx", "vx", 0xFF44AAFF),
                                ("vy", "vy", 0xFF44FF88),
                                ("yaw", "yaw", 0xFFFF8844),
                                ("err", "jnt err", 0xFF8888FF),
                                ("pitch", "tilt", 0xFF44FFFF),
                                ("chat", "chatter", 0xFF4444FF),
                            ):
                                with ui.HStack(height=ui.Pixel(26)):
                                    ui.Spacer(width=8)
                                    ui.Label(lab, width=ui.Pixel(70), style=_fst)
                                    _hud_plots[key] = ui.Plot(
                                        ui.Type.LINE, -1.0, 1.0, *([0.0] * _HIST),
                                        width=ui.Pixel(250), height=ui.Pixel(24),
                                        style={"color": col, "background_color": 0x30FFFFFF},
                                    )
                            ui.Spacer(height=8)
                    ui.Spacer()
                ui.Spacer(width=12)
        print("[play] HUD 활성 (우상단, 실시간 그래프 포함)", flush=True)
    except Exception as e:
        print(f"[play] HUD 비활성: {type(e).__name__} {e}", flush=True)


_ghost = None
if args_cli.ghost:
    _ghost = env.unwrapped.scene["ref_ghost"]
    _g_ids, _ = _ghost.find_joints(ACTUATOR_JOINT_NAMES, preserve_order=True)
    print(f"[play] 레퍼런스 고스트 활성 (y+{args_cli.ghost_offset:.2f} m)", flush=True)


@torch.inference_mode()
def _update_ghost():
    """고스트에 레퍼런스 관절각을 그대로 입히고 실제 로봇 옆에 세운다.

    inference_mode 데코레이터가 필요하다. env.step()이 inference_mode 안에서
    돌면서 Isaac Lab의 버퍼가 inference 텐서가 되는데, 그런 텐서는 같은
    컨텍스트 안에서만 in-place 수정이 허용된다.
    """
    if _ghost is None:
        return
    ref = u._current_reference_motion[:, 0:14]
    jp = _ghost.data.default_joint_pos.clone()
    jp[:, _g_ids] = ref
    ids = torch.arange(_ghost.num_instances, device=u.device)
    # 뻣뻣한 PD 목표로 준다 (텔레포트가 아니라 구동)
    _ghost.set_joint_position_target(jp, env_ids=ids)
    _ghost.write_data_to_sim()
    # 몸통은 수평·일정 높이로 고정한다. 처음엔 실제 로봇의 root_state를 그대로
    # 복사해 y로만 옮겼는데, 그러면 실제 로봇이 흔들리는 만큼 고스트도 같이
    # 흔들려 "레퍼런스가 원하는 자세"가 아니라 "실제 로봇의 흔들림 + 레퍼런스
    # 관절각"이 보인다. 레퍼런스 관절각은 애초에 수평인 몸통 기준으로 생성된
    # 값이므로, meshcat 재생처럼 몸통을 붙잡아 두고 다리만 움직이는 것이 맞다.
    root = torch.zeros(_ghost.num_instances, 7, device=u.device)
    root[:, 0] = u._robot.data.root_pos_w[:, 0]
    root[:, 1] = u._robot.data.root_pos_w[:, 1] + args_cli.ghost_offset
    root[:, 2] = u._terrain.env_origins[:, 2] + READY_BASE_HEIGHT
    yaw = u._path_yaw if _HAS_PATH else math_utils.euler_xyz_from_quat(u._robot.data.root_quat_w)[2]
    z = torch.zeros_like(yaw)
    root[:, 3:7] = math_utils.quat_from_euler_xyz(z, z, yaw)
    _ghost.write_root_pose_to_sim(root, env_ids=ids)
    _ghost.write_root_velocity_to_sim(torch.zeros(_ghost.num_instances, 6, device=u.device), env_ids=ids)


def _hist_push(key, val):
    h = _hist[key]
    h.append(max(-1.0, min(1.0, val)))
    if len(h) > _HIST:
        del h[0]
    if key in _hud_plots and len(h) == _HIST:
        _hud_plots[key].set_data(*h)


def _sim2real_stats():
    """실기와 **같은 정의**로 잰 진단 수치. 정의가 어긋나면 갭인지 측정 차이인지
    못 가리므로, 여기 있는 것은 전부 `~/rl_walk_log.csv` 로 재현 가능해야 한다."""
    global _prev_act
    import math as _m

    # 몸통 기울기 — projected_gravity 기준. 직립이면 (0,0,-1) 이므로 x,y 가 기울기.
    # 실기는 imu_map.projected_gravity(accel) 이 같은 벡터를 준다.
    g = u._robot.data.projected_gravity_b[0]
    pitch = _m.degrees(_m.atan2(float(g[0]), -float(g[2])))   # + 앞으로 숙임
    roll = _m.degrees(_m.atan2(-float(g[1]), -float(g[2])))

    w = u._robot.data.root_ang_vel_b[0]

    # 떨림 — 액션 변화 부호가 뒤집히는 비율. 실기 정지에서 68.3% 가 나왔다.
    # 백색잡음이면 50%, 그보다 높으면 음의 자기상관 = 능동 진동.
    act = u._actions[0].detach()
    chat = 0.5
    if _prev_act is not None:
        s = torch.sign(act - _prev_act)
        _dsign_hist.append(s)
        if len(_dsign_hist) > _S2R_WIN:
            del _dsign_hist[0]
        if len(_dsign_hist) > 1:
            S = torch.stack(_dsign_hist)
            chat = float((S[1:] * S[:-1] < 0).float().mean())
    _prev_act = act.clone()

    # 처짐 — 보낸 목표각 대비 실제 위치. 실기 좌 hip_pitch 가 6.77 deg 였다.
    jp = u._robot.data.joint_pos[0, u._joint_ids]
    sag = (u._motor_targets[0] - jp).abs()
    si = int(torch.argmax(sag))

    # 좌우 대칭 — joint_order 가 URDF FK 로 확정한 거울 규칙 기준.
    # 인덱스 텐서는 모듈 상단에서 CPU 로 만들어졌으므로 한 번만 옮긴다.
    global _SYM_L, _SYM_R, _SYM_S
    if _SYM_L.device != jp.device:
        _SYM_L, _SYM_R, _SYM_S = _SYM_L.to(jp.device), _SYM_R.to(jp.device), _SYM_S.to(jp.device)
    sym = (jp[_SYM_R] - _SYM_S * jp[_SYM_L]).abs()
    yi = int(torch.argmax(sym))

    tq = float(u._robot.data.applied_torque[0, u._joint_ids].abs().max())
    return {
        "pitch": pitch, "roll": roll,
        "gyro": float(torch.linalg.norm(w)),
        "gx": float(w[0]), "gy": float(w[1]), "gz": float(w[2]),
        "chat": chat,
        "sag": _m.degrees(float(sag[si])), "sag_j": _SHORT[si],
        "sym": _m.degrees(float(sym[yi])), "sym_j": _SYM_NAME[yi],
        "tq": tq,
    }


def _update_hud(tag, cx, cy, cw):
    if _hud is None:
        return
    v = u._robot.data.root_lin_vel_b[0]
    w = u._robot.data.root_ang_vel_b[0, 2]
    rf = u._current_reference_motion
    jp = u._robot.data.joint_pos[:, u._joint_ids][:, ACT_LEG_JOINT_IDX]
    ref_jp = rf[:, 0:14][:, REF_LEG_JOINT_IDX]
    err = float(torch.sum((jp - ref_jp) ** 2, dim=-1)[0])
    deg = (err / 10.0) ** 0.5 * 57.2958
    contact = u._get_foot_contact()[0]
    ref_c = (rf[0, 28:30] > 0.5).float()
    lines = [
        f"CMD       {tag}",
        f"          vx {cx:+.2f}  vy {cy:+.2f}  yaw {cw:+.2f}",
        "",
        f"ACTUAL    vx {v[0]:+.3f}  vy {v[1]:+.3f}  yaw {w:+.3f}",
        f"TRACKING  {100*abs(v[0])/max(abs(cx),1e-9):>5.0f}%" if abs(cx) > 1e-6 else "TRACKING     --",
        "",
        f"JOINT ERR {deg:.1f} deg  (sum {err:.3f})",
        f"CONTACT   actual {int(contact.sum())}/2   ref {int(ref_c.sum())}/2",
    ]
    if _HAS_PATH:
        pe = u._path_error()[0]
        yaw_err = float(torch.atan2(pe[2], pe[1])) * 57.2958
        lines += ["", f"PATH ERR  lat {float(pe[0])*1000:+.0f} mm   yaw {yaw_err:+.1f} deg"]

    s2r = _sim2real_stats()
    lines += [
        "",
        "── sim2real ──────────────────",
        # IMU 기준 몸통 기울기. 실기의 imu_map.projected_gravity() 와 같은 정의다.
        f"TILT      pitch {s2r['pitch']:+6.2f} deg   roll {s2r['roll']:+6.2f}",
        f"GYRO      |w| {s2r['gyro']:5.3f}  x{s2r['gx']:+.2f} y{s2r['gy']:+.2f} z{s2r['gz']:+.2f}",
        # 실기에서 68.3% 가 나온 그 지표. 50% = 백색잡음, 높을수록 자기진동.
        f"CHATTER   {s2r['chat']*100:4.1f} %   (50%=noise)",
        # 실기 좌 hip_pitch 가 6.77 deg 처져 있었다. 시뮬은 얼마인가.
        f"SAG       max {s2r['sag']:5.2f} deg  @{s2r['sag_j']}",
        f"SYMMETRY  max {s2r['sym']:5.2f} deg  @{s2r['sym_j']}",
        f"TORQUE    max {s2r['tq']:5.2f} Nm ({s2r['tq']/4.1*100:3.0f}% of 4.1)",
    ]
    _hud.text = "\n".join(lines)
    _hist_push("pitch", s2r["pitch"] / 15.0)
    _hist_push("chat", (s2r["chat"] - 0.5) * 2.0)

    # 최근 3초 궤적. 숫자만으로는 "순간적으로 얼마나 튀는지"가 안 보이는데,
    # 좌우 명령에서 요가 ±1.5 rad/s로 요동치면서 평균은 0에 가까웠던 것이
    # 바로 그 사각지대였다.
    for k, val, rng in (("vx", float(v[0]), 0.3), ("vy", float(v[1]), 0.3),
                        ("yaw", float(w), 2.0), ("err", deg / 20.0, 1.0)):
        h = _hist[k]
        h.append(max(-1.0, min(1.0, val / rng)))
        if len(h) > _HIST:
            del h[0]
        if k in _hud_plots and len(h) == _HIST:
            _hud_plots[k].set_data(*h)


# ── 조이스틱 ────────────────────────────────────────────────────────────
# 명령 범위는 env_cfg에서 그대로 가져온다. 스틱을 끝까지 밀었을 때 학습에서 본
# 상한에 정확히 닿아야 하고, 넘어가면 정책이 본 적 없는 명령이 된다.
_pad = None
_next_pad_probe = 0.0
if args_cli.joystick:
    from open_duck_mini_isaaclab.joystick_input import (  # noqa: E402
        BUTTON_A as _BTN_A,
        Gamepad,
        GamepadUnavailable,
        command_from_gamepad,
    )

    print(f"[play] Xbox: 왼 스틱 전후·횡이동, 오른 스틱 회전, A 정지 · vx {joystick_x_range}", flush=True)


def joystick_command():
    global _pad, _next_pad_probe
    now = time.monotonic()
    if _pad is None and now >= _next_pad_probe:
        _next_pad_probe = now + 1.0
        try:
            _pad = Gamepad(args_cli.joystick)
            print(f"[play] Xbox 연결: {args_cli.joystick}", flush=True)
        except GamepadUnavailable:
            return (0.0, 0.0, 0.0)
    if _pad is None:
        return (0.0, 0.0, 0.0)
    _pad.poll()
    if not _pad.connected:
        _pad = None
        return (0.0, 0.0, 0.0)
    return command_from_gamepad(_pad, joystick_x_range, env_cfg.lin_vel_y_range, env_cfg.ang_vel_yaw_range)

# ── 실기로 명령 중계 (--cmd-udp) ────────────────────────────────────────────
# 왜 UDP 인가: 명령은 **상태가 아니라 최신값**이다. 한 패킷을 놓쳐도 다음 것이
# 20 ms 뒤에 오므로 재전송할 이유가 없고, TCP 로 하면 끊겼을 때 재연결을 기다리며
# 오래된 명령을 붙들고 있게 된다. 실기 쪽은 워치독으로 끊김을 정지로 처리한다.
# ── 키보드 조종 수신 · 상태 송신 (2026-08-20) ───────────────────────────
#
# WebRTC 로 화면만 보내면 조향을 할 수 없다. 노트북에서 SSH 로 붙어 터미널
# 대시보드(scripts/console.py)를 띄우고, 그쪽에서 키를 눌러 여기로 UDP 명령을
# 보낸다. 상태는 JSON 으로 되돌려 대시보드에 그린다.
#
# 로컬호스트 UDP 라 지연은 무시할 수준이고, 끊기면 자동으로 정지로 떨어진다
# (실기 워치독과 같은 방식).
_listen_sock = None
_listen_cmd = [0.0, 0.0, 0.0]
_listen_at = 0.0
if args_cli.cmd_listen:
    import socket as _socket
    _listen_sock = _socket.socket(_socket.AF_INET, _socket.SOCK_DGRAM)
    _listen_sock.setblocking(False)
    _listen_sock.bind(("0.0.0.0", args_cli.cmd_listen))
    print(f"[play] 키보드 명령 수신 :{args_cli.cmd_listen} (UDP)", flush=True)

_telem_sock = None
_telem_addr = None
if args_cli.telem:
    import socket as _socket
    try:
        _th, _tp = args_cli.telem.rsplit(":", 1)
        _telem_addr = (_th, int(_tp))
    except ValueError:
        raise SystemExit(f"--telem 형식은 HOST:PORT 다: {args_cli.telem!r}")
    _telem_sock = _socket.socket(_socket.AF_INET, _socket.SOCK_DGRAM)
    _telem_sock.setblocking(False)
    print(f"[play] 상태 송신 -> {_telem_addr[0]}:{_telem_addr[1]}", flush=True)


def _poll_listen():
    """밀린 패킷을 모두 읽고 **가장 최근** 것만 쓴다. 0.5 초 끊기면 정지."""
    global _listen_at
    if _listen_sock is None:
        return None
    got = False
    while True:
        try:
            data, _ = _listen_sock.recvfrom(64)
        except BlockingIOError:
            break
        except OSError:
            break
        parts = data.decode("ascii", "ignore").strip().split(",")
        if len(parts) >= 3:
            try:
                _listen_cmd[:] = [float(x) for x in parts[:3]]
                got = True
            except ValueError:
                pass
    now = time.time()
    if got:
        _listen_at = now
    if now - _listen_at > 0.5:
        return (0.0, 0.0, 0.0)
    return tuple(_listen_cmd)


def _send_telem(cx, cy, cw):
    """로봇 상태를 JSON 한 줄로. 실패는 무시한다 (대시보드가 없을 수 있다)."""
    if _telem_sock is None:
        return
    import json as _json
    g = u._robot.data.projected_gravity_b[0]
    v = u._robot.data.root_lin_vel_b[0]
    w = u._robot.data.root_ang_vel_b[0]
    c = u._get_foot_contact()[0]
    jp = u._robot.data.joint_pos[0, u._joint_ids]
    tg = u._motor_targets[0]
    d = {
        "t": round(time.time(), 3),
        "cmd": [round(cx, 4), round(cy, 4), round(cw, 4)],
        "vel": [round(float(v[0]), 4), round(float(v[1]), 4), round(float(w[2]), 4)],
        "roll": round(math.degrees(math.atan2(-float(g[1]), -float(g[2]))), 2),
        "pitch": round(math.degrees(math.atan2(float(g[0]), -float(g[2]))), 2),
        "h": round(float(u._robot.data.root_pos_w[0, 2] - u._terrain.env_origins[0, 2]), 4),
        "contact": [int(bool(c[0])), int(bool(c[1]))],
        "jerr": round(float((jp - tg).abs().max()) * 57.2958, 2),
        "task": args_cli.task.replace("Isaac-OpenDuckMini-Joystick-", "").replace("-v0", ""),
    }
    try:
        _telem_sock.sendto(_json.dumps(d).encode(), _telem_addr)
    except OSError:
        pass


_cmd_sock = None
_cmd_addr = None
_cmd_seq = 0
if args_cli.cmd_udp:
    import socket as _socket
    import struct as _struct

    try:
        _h, _p = args_cli.cmd_udp.rsplit(":", 1)
        _cmd_addr = (_h, int(_p))
    except ValueError:
        raise SystemExit(f"--cmd-udp 형식은 HOST:PORT 다: {args_cli.cmd_udp!r}")
    _cmd_sock = _socket.socket(_socket.AF_INET, _socket.SOCK_DGRAM)
    _cmd_sock.setblocking(False)
    print(f"[play] 명령 중계 -> {_cmd_addr[0]}:{_cmd_addr[1]}  (UDP)", flush=True)
    print("[play] ⚠️ 실기가 같은 명령으로 함께 움직인다. 로봇을 매달아 놓았는지 확인할 것.",
          flush=True)


def _send_cmd(cx: float, cy: float, cw: float, estop: bool) -> None:
    """(seq, 보낸시각, vx, vy, yaw, estop) 24 바이트. 실패는 무시한다.

    보내기가 60 Hz 루프를 붙잡으면 안 되므로 논블로킹이고, 버퍼가 차서 실패해도
    다음 스텝에 새 값이 나가니 그냥 넘긴다.
    """
    global _cmd_seq
    if _cmd_sock is None:
        return
    _cmd_seq += 1
    try:
        _cmd_sock.sendto(
            _struct.pack("<IdfffB", _cmd_seq & 0xFFFFFFFF, time.time(),
                         float(cx), float(cy), float(cw), 1 if estop else 0),
            _cmd_addr)
    except OSError:
        pass


# ── 관절추종 로그 ──────────────────────────────────────────────────────
# 실기 `~/rl_walk_log.csv` 와 **열 이름·정의를 똑같이** 맞춘다. 그래야
# scripts/diag/track_stats.py 한 자로 둘 다 잴 수 있다. goal_* 은 실기의
# set_position_vec() 반환값(= 실제로 서보에 나간 각도, rad)에 해당하는
# u._motor_targets 이고, pos_* 는 실측 관절각이다.
_track_f = _track_w = None
if args_cli.track_csv:
    import csv as _csv
    _track_f = open(args_cli.track_csv, "w", newline="")
    _track_w = _csv.writer(_track_f)
    _track_w.writerow(["t", "cmd_vx", "cmd_vy", "cmd_wz"]
                      + [f"goal_{n}" for n in ACTUATOR_JOINT_NAMES]
                      + [f"pos_{n}" for n in ACTUATOR_JOINT_NAMES]
                      # 몸통 자세·각속도·접지도 실기와 같은 이름으로 남긴다.
                      # 관절만으로는 "덜컹거린다" 를 못 잰다 — 목표각이
                      # 매끈해도 몸통이 흔들릴 수 있고, 실제로 그랬다
                      # (2026-08-13: 실기 목표각 떨림은 심보다 낮은데
                      #  roll 이 21도 진폭으로 흔들렸다).
                      + ["proj_grav_x", "proj_grav_y", "proj_grav_z",
                         "gyro_x", "gyro_y", "gyro_z", "contact_l", "contact_r"]
                      # 몸통 기준 실제 속도. **명령 추종**을 재려면 이게 있어야
                      # 한다 — 지금까지 로그에 없어서 걸음 품질 표가 우선순위
                      # 1 위인 추종을 아예 못 봤다 (2026-08-14 추가).
                      # 실기에는 오도메트리가 없어 이 열이 비므로, 읽는 쪽은
                      # 없을 때를 견뎌야 한다.
                      + ["vel_x", "vel_y", "vel_z", "terminated"])
    print(f"[play] 관절추종 로그: {args_cli.track_csv}")


def _track_row(t, cx, cy, cw):
    if _track_w is None:
        return
    tgt = u._motor_targets[0].detach().cpu().tolist()
    pos = u._robot.data.joint_pos[0, u._joint_ids].detach().cpu().tolist()
    g = u._robot.data.projected_gravity_b[0].detach().cpu().tolist()
    w = u._robot.data.root_ang_vel_b[0].detach().cpu().tolist()
    c = u._get_foot_contact()[0].detach().cpu().tolist()
    _track_w.writerow([f"{t:.4f}", f"{cx:.4f}", f"{cy:.4f}", f"{cw:.4f}"]
                      + [f"{v:.6f}" for v in tgt] + [f"{v:.6f}" for v in pos]
                      + [f"{v:.6f}" for v in g] + [f"{v:.6f}" for v in w]
                      + [f"{int(bool(v))}" for v in c[:2]]
                      + [f"{v:.6f}" for v in
                         u._robot.data.root_lin_vel_b[0].detach().cpu().tolist()]
                      + [int(u.reset_terminated[0])])


if args_cli.record:
    # Prime the render product before Gym captures the first physics step.
    for _ in range(10):
        u.render()
obs = env.get_observations()
_timeline = CommandTimeline(args_cli.command_session) if args_cli.command_session else None
_ops_log = SessionLog(args_cli.ops_log_root, 'sim', {
    'tag': args_cli.session_tag, 'checkpoint': file_identity(args_cli.checkpoint),
    'urdf': file_identity(args_cli.urdf) if args_cli.urdf else None,
    'urdf_cad_mass_kg': mass if args_cli.urdf else None,
    'command_trace': args_cli.command_session, 'command_offset_s': args_cli.command_offset,
    'task': args_cli.task, 'joint_order': list(ACTUATOR_JOINT_NAMES),
    'units': 'SI; joint rad; obs is pre-step, position/velocity/goal are post-step',
    'control_hz': 1 / dt,
}) if args_cli.ops_log_root else None
_rt_t0 = time.time()          # 실시간 배속 측정 기준
# 종료는 **시뮬 스텝**으로 센다. 벽시계로 재면 --hold(시뮬 시간)와 단위가 달라
# 진다: 이 루프는 dt 에서 남는 시간만 재우므로 렌더링이 무거우면 조용히
# 슬로모션이 되고, 그때 벽시계 --seconds 는 내용을 잘라 버린다 (2026-08-20,
# 녹화가 실시간 0.42 배로 돌아 6 방향 중 2.6 개만 담겼다).
max_steps = max(1, int(args_cli.seconds / dt))
step = 0
hold_steps = max(1, int(args_cli.hold / dt))
lead_steps = round(args_cli.lead_in / dt)
cur_idx = -1
while simulation_app.is_running() and step < max_steps:
    t0 = time.time()
    if _timeline is not None:
        cx, cy, cw = _timeline.at(step * dt + args_cli.command_offset)
    elif args_cli.joystick:
        cx, cy, cw = joystick_command()
    elif _listen_sock is not None:
        cx, cy, cw = _poll_listen()
    elif args_cli.cycle:
        if step < lead_steps:
            cx = cy = cw = 0.0
        else:
            idx = ((step - lead_steps) // hold_steps) % len(CYCLE)
            if idx != cur_idx:
                cur_idx = idx
                nm, cx, cy, cw = CYCLE[idx]
                print(f"\n[play] ▶ {nm}  cmd=({cx:+.2f}, {cy:+.2f}, {cw:+.2f})", flush=True)
            _, cx, cy, cw = CYCLE[idx]
    else:
        cx, cy, cw = args_cli.cmd_x, args_cli.cmd_y, args_cli.cmd_yaw
    u._command[:, 0] = cx
    u._command[:, 1] = cy
    u._command[:, 2] = cw
    if back_policy is not None:
        # Match the Jetson's switching thresholds to avoid chatter near vx=0.
        select_back = cx < (-0.005 if using_back else -0.02)
        if select_back != using_back:
            print(f"[play] 정책 {'V90 후진' if select_back else 'V92 기본'} · vx={cx:+.3f}", flush=True)
        using_back = select_back
    # 화면의 로봇에 넣는 것과 **같은 값**을 보낸다 (클램프 뒤). 조이스틱 A 는
    # 이 스크립트에서 이미 명령을 0 으로 만드는데, 실기에는 0 이 아니라 정지
    # 의사를 명시적으로 알려야 워치독과 구분된다.
    if _cmd_sock is not None:
        _send_cmd(cx, cy, cw, bool(_pad is not None and _pad.button(_BTN_A)))
    with torch.inference_mode():
        _raw_obs = obs['policy'][0].detach().cpu().tolist() if _ops_log else None
        active_policy = back_policy if using_back else policy
        _policy_action = active_policy(obs)
        obs, _, _, _ = env.step(_policy_action)
    if _ops_log:
        _ops_log.record('control', step=step, t_s=step * dt, command=[cx, cy, cw],
                        obs=_raw_obs, action=_policy_action[0].detach().cpu().tolist(),
                        goal=u._motor_targets[0].detach().cpu().tolist(),
                        position=u._robot.data.joint_pos[0, u._joint_ids].detach().cpu().tolist(),
                        velocity=u._robot.data.joint_vel[0, u._joint_ids].detach().cpu().tolist(),
                        gravity=u._robot.data.projected_gravity_b[0].detach().cpu().tolist())
    if _telem_sock is not None and step % 3 == 0:
        _send_telem(cx, cy, cw)
    _track_row(step * dt, cx, cy, cw)
    _draw_overlay()
    _update_ghost()
    # 조이스틱일 때 cur_idx 는 -1 이라 CYCLE[cur_idx] 를 쓰면 엉뚱하게 TURN 이 뜬다.
    if _pad is not None:
        mode_tag = ("JOY V90" if using_back else "JOY V92") if back_policy is not None else "JOY"
    elif args_cli.joystick:
        mode_tag = "PAD 대기"
    else:
        mode_tag = (CYCLE[cur_idx][0] if cur_idx >= 0 else "STOP") if args_cli.cycle else "고정"
    if args_cli.hud:
        _update_hud(mode_tag, cx, cy, cw)
    step += 1
    if step % 100 == 0:
        v = u._robot.data.root_lin_vel_b[0, :2]
        w = u._robot.data.root_ang_vel_b[0, 2]
        tag = mode_tag
        extra = f"  다리-몸통 최소 {_selfcol_min*1000:.0f}mm" if args_cli.overlay else ""
        # 실시간 배속. 이 루프는 dt 에서 **남는 시간만** 재우므로, 렌더링과
        # 오버레이가 dt(20 ms)를 넘으면 조용히 슬로모션이 된다. 그러면 화면의
        # 로봇만 느려 보이고 실기는 정상 속도라, 같은 정책인데 "심은 천천히
        # 걷는데 실기는 너무 빠르다"로 오독하게 된다 (2026-08-10 실제로 겪음).
        _wall = time.time() - _rt_t0
        _rtf = (100 * dt) / _wall if _wall > 0 else 0.0
        _rt_t0 = time.time()
        rt = f"  실시간 {_rtf:.2f}x" + ("  <<< 슬로모션" if _rtf < 0.9 else "")
        print(f"[play] {tag:4} vx={v[0]:+.3f} vy={v[1]:+.3f} yaw={w:+.3f}  (cmd {cx:+.2f},{cy:+.2f},{cw:+.2f}){extra}{rt}", flush=True)
    sleep = dt - (time.time() - t0)
    if sleep > 0 and not args_cli.record:
        time.sleep(sleep)
if _track_f is not None:
    _track_f.close()
if _ops_log is not None:
    _ops_log.close()
if _pad is not None:
    _pad.close()
env.close()
simulation_app.close()
