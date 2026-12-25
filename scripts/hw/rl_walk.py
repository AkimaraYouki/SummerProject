#!/usr/bin/env python3
"""RL 보행 정책 실기 배포 루프 (Jetson).

    ssh -t parksuho@192.168.137.7 \
        'python3 ~/rl_walk.py --onnx ~/policy/policy.onnx --dry-run'
    ssh -t parksuho@192.168.137.7 \
        'python3 ~/rl_walk.py --onnx ~/policy/policy.onnx --vx 0.10'

────────────────────────────────────────────────────────────────────────
⚠️  로봇을 **매달아 놓고** 처음 돌릴 것. 바닥에 세우면 넘어질 수 있다.
────────────────────────────────────────────────────────────────────────

이 스크립트는 데스크탑 `open_duck_mini_isaaclab` 리포의 joystick_env.py /
joystick_env_cfg.py / joint_order.py / imu_map.py 를 실기용으로 이식한 것이다.
2026-08-08 `docs/handoff/onnx_deploy_2026-08-08.md`(데스크탑, 배포 계약 문서)
+ 실제 소스(joystick_env.py/joystick_env_cfg.py) 대조로 검증 완료. 대상은
`imitation_v34c10`(JoystickEnvCfg_V34C10, iter 2999, 현재 최고 성능) — v34u 는
v34c10 을 상속하고 관측/액션 계약이 완전히 같으므로 v34u 로 바뀌어도 이 스크립트는
그대로 쓴다. 이 계열은 observation_space=107, state_space=211,
lock_head_joints=true, use_path_frame=true, use_gravity_obs=true,
gait_period_steps=27(ref_g125, 0.54s@50Hz), standstill_hold=true.
다른 체크포인트를 쓰면 이 값들이 안 맞을 수 있으니 params/env.yaml 을
다시 확인할 것.

관측벡터 (107차원, 이 순서 그대로):
    gyro(3) + accel(3, 중력 포함) + command(7: vx,vy,wz,neck_pitch,head_pitch,
    head_yaw,head_roll — 뒤 4개는 lock_head_joints=true 라 항상 0) +
    joint_pos_rel(14, present-READY) + joint_vel*0.05(14) +
    last_act(14) + last_last_act(14) + last_last_last_act(14) +
    motor_targets(14) + feet_contact(2, left/right) + imitation_phase(2, cos/sin) +
    path_error(3, lateral·cos(yaw_err)·sin(yaw_err)) + projected_gravity(3)

머리 4축(neck_pitch/head_pitch/head_yaw/head_roll)은 lock_head_joints=true 라
정책이 안 움직인다 — 항상 READY 자세로 고정해서 내보낸다.

⚠️ path_error 는 실기에 없는 값이다 — 로봇의 절대 위치/방향 오차인데 이
로봇엔 오도메트리/모션캡처가 없다. Disney BD-X 논문(arXiv 2501.05204)도
실기에서 이걸 정확히 어떻게 복원하는지 명시하지 않는다. 2026-08-08 결정
(사용자): **[0, 1, 0]으로 고정** — "명령대로 완벽히 가고 있다"는 뜻(옆으로
안 새고 방향도 안 틀어짐)으로 두고 일단 돌려본다. 실제로는 로봇이 새거나
틀어져도 정책이 그걸 관측으로 못 받으니 그만큼 보정을 못 한다 — 순수
전진/제자리 테스트로 시작하고, 옆으로 새는 정도를 보고 필요하면 나중에
실제 오도메트리를 추가할 것.

안전 설계 (기존 dxl_bridge.py/play_ref_gait.py 와 같은 원칙):
  * 전류 제한 (기본 700 unit = 1.88 A).

    **이 값은 학습 설정과 짝이다. 마음대로 낮추면 정책이 못 걷는다.**
    `robot_cfg.py` 의 `XM430_CONT_TORQUE_700 = 3.16 N·m` 이 바로 "실기가
    700 틱으로 돈다" 는 전제에서 나온 값이다 (τ = 1.96·(I − 0.27)).

    2026-08-12 까지 기본값이 350 (0.94 A → 1.32 N·m) 이었다. 즉 실기는
    심이 가정한 토크의 **42 %** 로 돌고 있었다. 심 정책은 무릎에 3.16 N·m
    를 쓸 수 있다고 배웠는데 실기는 1.32 N·m 에서 잘렸으니, 체중을 받는
    순간 무릎이 밀려 내려가고 앞으로 무너진다 — 그게 "앞으로 꼬구라진다"
    의 정체다. 위 문단은 원래 "주저앉으면 --current 를 올릴 것" 이라고
    적혀 있었는데, 정확히 그 증상이 났는데도 아무도 올리지 않았다.

    올릴 때의 대가: 700 틱은 스톨 전류 2.3 A 의 82 % 라 연속으로 물리면
    발열과 Overload 래치가 온다. 매 스텝 temp/hw_error 를 찍으니 60 °C
    를 넘으면 멈출 것. v42 에서 Overload 를 본 적이 있다.
  * 모터 목표 속도 제한 (max_motor_velocity=4.82 rad/s, 학습 설정과 동일) —
    정책 출력이 튀어도 급격한 점프를 못 만든다.
  * URDF 관절 한계 클램프 (rustypot_hwi.tick_of 안에서).
  * 현재 자세 -> READY 자세로 smoothstep 램프인 (급출발 없음).
  * Ctrl+C / SIGHUP / SIGTERM -> 즉시 현재 위치 홀드.
  * 실행 중 아무 때나 콘솔에 sss + 엔터 -> 비상정지 (Ctrl+C 와 동일하게 즉시 홀드).
  * TTY 가 아니면 거부.

2026-08-08: 매 루프 SyncRead 를 다리 10축만으로 줄였다(get_leg_pos_vel, 머리 4축
제외 — lock_head_joints=true 라 정책이 안 씀). 14축일 때 실측 ~28ms/루프 ·
28.8Hz 였는데, 10축으로 줄면 그 비율만큼(대략 20ms대) 빨라져 50Hz 예산에 더
가까워질 것으로 기대. 머리 4축은 항상 READY 라 가정하고 joint_pos_rel/vel 을
0으로 채운다 — 실제로 손으로 건드리는 등 READY 에서 벗어나 있어도 정책은 그걸
모른다(어차피 lock_head_joints=true 라 정책 출력도 무시되니 상관없음).

같이 배포해야 하는 파일: rustypot_hwi.py, feet_contacts.py (같은 홈 디렉터리).
"""

import argparse
import csv
import json
import math
import os
import signal
import struct
import sys
import threading
import time

import numpy as np
import onnxruntime as ort
from smbus2 import SMBus, i2c_msg

from feet_contacts import FeetContacts
from ops_runtime import SessionLog, file_identity
from rustypot_hwi import (HWI, NAMES, IDS, LEG_NAMES, LEG_IDS, BY_NAME, TICK_RAD,
                          LEG_P_MATCHED, SIM_STIFFNESS, joint_stiffness, tick_of, rad_of)

# ── 관절 상수 (source: joystick_env_cfg.py READY_JOINT_POS_G125_ZNECK, 2026-08-08
# 데스크탑에서 직접 대조 확인 — joint_order.py 의 7/28 자 READY_JOINT_POS 는
# ref_g125/Z넥 이전 값이라 다리 쪽이 최대 26° 까지 어긋난다. 쓰지 말 것). ──
READY_JOINT_POS = {
    "left_hip_yaw": -0.0031, "left_hip_roll": 0.0207, "left_hip_pitch": 0.8952,
    "left_knee": -1.5693, "left_ankle": 0.7444,
    "neck_pitch": 0.5236, "head_pitch": 0.5236, "head_yaw": 0.0, "head_roll": 0.0,
    "right_hip_yaw": -0.0037, "right_hip_roll": -0.0104, "right_hip_pitch": 0.9315,
    "right_knee": 1.6000, "right_ankle": -0.7388,
}
READY_ARR = np.array([READY_JOINT_POS[n] for n in NAMES], dtype=np.float32)



def lean_back_rotation(deg: float) -> np.ndarray:
    """IMU 벡터에 곱할 회전. 정책이 **앞으로 deg 만큼 숙인 줄** 알게 만든다.

    2026-09-16. 실기가 전부 앞으로 넘어졌다. 원인은 실물 무게중심이 정책이
    학습한 위치보다 앞에 있기 때문이다. 재학습 없이 보정하는 방법으로, IMU 가
    앞으로 기울어 장착된 것처럼 관측을 돌린다. 정책은 자기가 숙였다고 판단하고
    **스스로 몸통을 뒤로 젖힌다** — 관절 목표에 직접 오프셋을 더하면 폐루프
    정책이 그걸 도로 되돌리려 싸우지만, 이 방식은 정책의 균형 제어를 그대로 쓴다.

    몸통을 1 도 젖히면 전체 무게중심이 약 1.0 mm 뒤로 간다 (상체 65.9 %,
    고관절 위 87 mm — m2894 모델, READY 자세).

    부호: 몸통 +x 앞 / +z 위. y 축 +deg 회전은 기수를 숙이는 방향이고, 똑바로 선
    상태의 projected_gravity 는 (sin deg, 0, -cos deg) 가 된다 — 심에서 실제로
    deg 만큼 숙였을 때와 같은 값이다.
    """
    t = np.radians(deg)
    c, s = np.cos(t), np.sin(t)
    # R_y(t) 의 전치. 물리 벡터를 "숙인 몸통" 좌표로 옮긴다.
    return np.array([[c, 0.0, -s], [0.0, 1.0, 0.0], [s, 0.0, c]], dtype=np.float64)

def _ready_from_meta(meta: dict):
    """정책 메타의 ready_joint_pos 로 READY_ARR 을 덮는다.

    관측이 `joint_pos_rel = pos - READY` 라 READY 가 학습 설정과 다르면 정책이
    **전 관절에서 밀린 관측**을 받는다. 2026-08-12 에 실제로 겪었다 — 잿슨이
    v40 자세(left_knee -1.5693)를 든 채 v41 정책(-1.7483)을 돌려 무릎 관측이
    10.3도 어긋났고, 정책이 계속 무릎을 펴려 밀어 발이 안 뜨고 앞으로 고꾸라졌다.
    하드코딩을 남겨 두면 반드시 다시 어긋나므로 메타를 우선한다.
    """
    r = (meta or {}).get("ready_joint_pos") or {}
    if not r:
        return None
    missing = [n for n in NAMES if n not in r]
    if missing:
        print(f"[rl_walk] !! 메타 ready_joint_pos 에 빠진 관절 {missing} — 내장 표를 쓴다")
        return None
    arr = np.array([r[n] for n in NAMES], dtype=np.float32)
    diff = np.degrees(arr - READY_ARR)
    if np.abs(diff).max() > 0.05:
        print("[rl_walk] READY 를 정책 메타에서 가져왔다. 내장 표와 다른 축:")
        for n, dv in zip(NAMES, diff):
            if abs(dv) > 0.05:
                print(f"           {n:16} {dv:+7.2f}도")
    else:
        print("[rl_walk] READY 메타 = 내장 표 (차이 없음)")
    return arr
HEAD_IDX = [NAMES.index(n) for n in ("neck_pitch", "head_pitch", "head_yaw", "head_roll")]
LEG_IDX = [NAMES.index(n) for n in LEG_NAMES]

ACTION_SCALE = 0.25
DOF_VEL_SCALE = 0.05
MAX_MOTOR_VEL = 4.82        # rad/s, joystick_env_cfg.py max_motor_velocity (전 계열 공통)
GAIT_PERIOD_STEPS = 27      # ref_g125 레퍼런스 주기, 0.54s @ 50Hz (joystick_env.py._gait_period_steps)
STANDSTILL_HOLD_THRESH = 0.01  # ‖command[:3]‖ 이하면 위상을 0(=cos,sin=1,0)에 고정
CONTROL_HZ = 50.0


def deployment_registers(hwi):
    """Read actual mode/gains/current limits once, outside the timed loop."""
    modes = hwi.io.sync_read_raw_data(IDS, 11, 1)
    gains = hwi.io.sync_read_raw_data(IDS, 80, 6)
    limits = hwi.io.sync_read_raw_data(IDS, 38, 2)
    goals = hwi.io.sync_read_raw_data(IDS, 102, 2)
    return {n: {'id': i, 'operating_mode': modes[k][0],
                'position_d': struct.unpack('<HHH', gains[k])[0],
                'position_i': struct.unpack('<HHH', gains[k])[1],
                'position_p': struct.unpack('<HHH', gains[k])[2],
                'current_limit_ticks': int.from_bytes(limits[k], 'little'),
                'goal_current_ticks': int.from_bytes(goals[k], 'little', signed=True)}
            for k, (n, i) in enumerate(zip(NAMES, IDS))}


#: 이 아래로 떨어지면 브라운아웃으로 보고 멈춘다 (V).
#: XM430 의 Min Voltage Limit 레지스터가 95 = 9.5 V 이고 그 아래는 규격 밖이라
#: 명령해도 토크가 안 난다. 여유를 조금 두고 10.0 으로 잡았다.
BROWNOUT_V = 10.0
#: 몇 번 연속으로 낮아야 멈출지. VOLT_PERIOD(25 스텝 = 0.5 초) × 이 값.
BROWNOUT_HOLD = 2
#: 심이 관절 하나에 허용하는 최대 토크 (N·m). robot_cfg.py 의
#: XM430_CONT_TORQUE_700 (DCMotor 계열) 과 같은 값. 메타에 effort_limit 이
#: 있으면 그쪽이 이긴다 — ImplicitActuator 계열(v42/v44/v46)은 4.1 이다.
#: 실기 --current 를 이 값과 맞추라고 시작할 때 비교해서 찍는다.
SIM_EFFORT_LIMIT = 3.16
DT = 1.0 / CONTROL_HZ
NUM_COMMANDS = 7             # vx, vy, wz, neck_pitch, head_pitch, head_yaw, head_roll (뒤 4개 항상 0)

# path_error 고정값 (2026-08-08 결정, docstring 참고): [lateral=0, cos(yaw_err)=1, sin(yaw_err)=0]
PATH_ERROR_FIXED = np.array([0.0, 1.0, 0.0], dtype=np.float32)

# --path-imu: 방향 오차만 자이로로 복원한다 (2026-08-18).
#
# 사용자 증상: "회전이 잘 안 되고, 게걸음을 시키면 애가 회전을 한다. 그냥
# 앞으로 갈 때도 양옆으로 드리프팅한다."  셋 다 **방향** 문제다.
#
# path_error 는 [횡방향오차, cos(방향오차), sin(방향오차)] 인데 실기에서는
# [0,1,0] 상수 — 정책에게 "완벽히 잘 가고 있다" 고 계속 거짓말을 해 왔다.
# 그러니 틀어져도 관측으로 안 들어가서 보정할 방법이 없다.
#
# 횡방향 오차는 오도메트리가 필요해 못 만든다. 그러나 **방향 오차 두 성분은
# 자이로 z 적분으로 만들 수 있다.** 실기 로그로 부호도 확인했다 —
# cmd_wz > 0 일 때 gyro_z 평균 +0.186, cmd_wz < 0 일 때 -0.262 로 부호가
# 일치하므로 그대로 적분하면 된다.
#
# 무명령 구간 gyro_z 평균이 +0.0048 rad/s (0.27 도/s) 라 바이어스 보정이
# 필요하다. arm 직후 정지 상태에서 평균을 내어 뺀다.
# 자이로 z 바이어스. **추정하지 않는다.**
#
# 1 차 구현은 arm 직후 1 초 평균으로 재려 했는데, 그때 로봇은 rampin 으로
# READY 자세를 잡느라 **움직이고 있다.** 실제로 -0.0203 rad/s (-1.16 도/s) 가
# 나왔고, 35.9 초 정지 주행에서 그것이 +41.7 도의 가짜 회전으로 쌓여
# yaw_err 가 +32.2 도까지 갔다 (실제 회전은 -7.3 도뿐이었다). 사용자가 본
# "발이 조금씩 돌아간다" 가 이것이다.
#
# 토크를 끈 정지 상태에서 imu_check 로 재 보니 gyro_z 는 거의 0 이다.
# 그래서 0 으로 둔다. 필요하면 --gyro-bias 로 넣는다.
GYRO_BIAS_DEFAULT = 0.0


#: --onnx-back 전환 문턱 (m/s). 히스테리시스 — vx 가 0 근처에서 흔들려도
#: 정책이 매 스텝 바뀌지 않게 들어갈 때와 나올 때 문턱을 다르게 둔다.
BACK_ENTER_VX = -0.02
BACK_LEAVE_VX = -0.005


def choose_back_policy(using_back: bool, vx: float) -> bool:
    """후진 정책을 쓸지 정한다. v89(전진 전용)/v90(후진 전용) 짝을 위한 것.

    후진 정책은 vx 가 BACK_ENTER_VX 보다 작아질 때 켜지고, BACK_LEAVE_VX 보다
    커질 때 꺼진다. 정지·제자리 회전·옆걸음(vx = 0)은 전진 정책이 맡는다.
    """
    if using_back:
        return vx < BACK_LEAVE_VX
    return vx < BACK_ENTER_VX


def yaw_sample_interval(previous_ns: int | None, current_ns: int) -> float:
    """Use IMU read timestamps for heading integration, bounding long stalls."""
    if previous_ns is None:
        return DT
    return min(max((current_ns - previous_ns) / 1e9, 0.0), 0.100)


def leash_path_yaw(robot_yaw: float, path_yaw: float, clip: float) -> float:
    """방위 오차가 ±clip 을 넘지 않게 경로 방향을 로봇 쪽으로 끌어온다.

    경로 방향은 회전 **명령**을 적분한 값이다. 실기가 명령보다 느리게 돌면
    오차가 계속 쌓이고, 180 도를 넘는 순간 wrap 되어 부호가 뒤집힌다 — 정책은
    "너무 돌았다" 고 믿고 반대로 돈다. 심에서는 회전 추종이 좋아 오차가 거의
    쌓이지 않으니 그런 값을 본 적도 없다. 끈에 묶어 두면 오차는 ±clip 에서
    멈추고, 정책은 "덜 돌았다, 더 돌아라" 는 신호를 계속 받는다.
    clip <= 0 이면 아무것도 안 한다.
    """
    if clip <= 0.0:
        return path_yaw
    e = _wrap(robot_yaw - path_yaw)
    if e > clip:
        return _wrap(robot_yaw - clip)
    if e < -clip:
        return _wrap(robot_yaw + clip)
    return path_yaw


def _wrap(a: float) -> float:
    """(-pi, pi] 로 감는다."""
    return math.atan2(math.sin(a), math.cos(a))

# 2026-08-09: 오른다리(특히 hip_roll/yaw)가 실기에서 왼다리와 다르게 움직이는
# 문제를 사후분석하려고 매 스텝을 CSV로 남긴다. 매번 덮어쓴다 — 직전 실행만 본다.
LOG_PATH = os.path.expanduser("~/rl_walk_log.csv")
LOG_KEEP_DIR = os.path.expanduser("~/rl_logs")   # 직전 실행들을 여기 보관한다
LOG_KEEP_N = 20


def rotate_log(keep=LOG_KEEP_N):
    """직전 실행 로그를 ~/rl_logs 로 옮긴다. 이름은 그 실행의 시작 시각·정책.

    2026-09-18 에 v89 실기 로그를 잃었다. 다음 실행(v88)이 같은 파일을 덮어써서
    회전 중 넘어진 그 판의 기록이 사라졌다. 증상을 보고 로그를 찾는 순서라
    덮어쓰기는 늘 한 판 늦는다.
    """
    if not os.path.exists(LOG_PATH):
        return None
    meta_path = os.path.splitext(LOG_PATH)[0] + ".meta.json"
    stamp, tag = time.strftime("%m%d_%H%M%S", time.localtime(os.path.getmtime(LOG_PATH))), "unknown"
    try:
        with open(meta_path) as f:
            old = json.load(f)
        stamp = old.get("started", stamp).replace("-", "").replace(" ", "_").replace(":", "")[4:]
        tag = os.path.basename(os.path.dirname(old.get("onnx") or "")) or "zeroact"
    except Exception:                                            # noqa: BLE001
        pass
    os.makedirs(LOG_KEEP_DIR, exist_ok=True)
    base = os.path.join(LOG_KEEP_DIR, f"{stamp}_{tag}")
    os.replace(LOG_PATH, base + ".csv")
    if os.path.exists(meta_path):
        os.replace(meta_path, base + ".meta.json")
    old_files = sorted(f for f in os.listdir(LOG_KEEP_DIR) if f.endswith(".csv"))
    for f in old_files[:-keep]:                                  # 오래된 것부터 버린다
        os.remove(os.path.join(LOG_KEEP_DIR, f))
        mj = os.path.join(LOG_KEEP_DIR, f[:-4] + ".meta.json")
        if os.path.exists(mj):
            os.remove(mj)
    return base + ".csv"

# ── IMU (BNO055, imu_check.py 와 같은 레지스터) ─────────────────────────────
IMU_BUS = 7
IMU_ADDR = 0x28
REG_ACC_DATA = 0x08
REG_GRV_DATA = 0x2E   # NDOF 융합이 분리해 낸 **중력만** 벡터
REG_GYR_DATA = 0x14
REG_UNIT_SEL = 0x3B
REG_OPR_MODE = 0x3D
REG_PWR_MODE = 0x3E
MODE_CONFIG = 0x00
MODE_NDOF = 0x0C
ACC_LSB = 100.0
GYR_LSB = 16.0
IMU_CAL_JSON = os.path.expanduser("~/imu_calibration.json")

_hold = {"stop": False}


class Imu:
    def __init__(self, bus_num=IMU_BUS, addr=IMU_ADDR):
        self.bus = SMBus(bus_num)
        self.addr = addr
        self.axis_matrix = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
        if os.path.exists(IMU_CAL_JSON):
            with open(IMU_CAL_JSON) as f:
                self.axis_matrix = json.load(f)["matrix"]
        self._wake()

    def _rd(self, reg, n):
        w = i2c_msg.write(self.addr, [reg])
        r = i2c_msg.read(self.addr, n)
        self.bus.i2c_rdwr(w, r)
        return list(r)

    def _wr(self, reg, val):
        self.bus.write_byte_data(self.addr, reg, val)

    def _wake(self):
        self._wr(REG_PWR_MODE, 0x00)
        time.sleep(0.02)
        self._wr(REG_OPR_MODE, MODE_CONFIG)
        time.sleep(0.03)
        self._wr(REG_UNIT_SEL, 0x00)
        time.sleep(0.01)
        self._wr(REG_OPR_MODE, MODE_NDOF)
        time.sleep(0.05)

    def _s16(self, lo, hi):
        v = lo | (hi << 8)
        return v - 65536 if v & 0x8000 else v

    def _vec(self, reg, lsb):
        d = self._rd(reg, 6)
        return tuple(self._s16(d[i], d[i + 1]) / lsb for i in (0, 2, 4))

    def read(self):
        """(gyro[rad/s], accel[m/s^2, 중력 포함], grav[m/s^2, 중력만]) — 몸통 프레임.

        accel 과 grav 를 **따로** 돌려주는 이유는 심에서 이 둘의 출처가 다르기
        때문이다 (joystick_env.py._get_observations):
          - 관측의 accelerometer 3칸 = `imu.data.lin_acc_b` — 접지 충격까지 들어간
            더러운 센서값이다. 실기도 생 ACC_DATA 를 그대로 써야 맞다.
          - 관측의 projected_gravity 3칸 = `robot.data.projected_gravity_b` —
            몸통 쿼터니언에서 뽑은 **참 중력방향**이고, 노이즈는 ±0.1 균등뿐이다.
            실기에서 생 가속도를 정규화해 쓰면 접지 충격이 그대로 섞여, 20 ms 에
            30° 씩 튀는 값이 학습 분포 밖에서 들어간다.
        BNO055 는 NDOF 융합으로 중력만 분리한 벡터를 GRV_DATA(0x2E)에 이미
        내놓고 있다 (2026-08-10 실측: 크기 9.806, std 0.0000 / 생 ACC 는 9.746,
        std 0.023). 주소 하나 차이다.
        """
        a = self._vec(REG_ACC_DATA, ACC_LSB)
        v = self._vec(REG_GRV_DATA, ACC_LSB)
        g = self._vec(REG_GYR_DATA, GYR_LSB)
        g = tuple(x * math.pi / 180.0 for x in g)
        m = self.axis_matrix
        rmp = lambda u: tuple(sum(m[i][j] * u[j] for j in range(3)) for i in range(3))
        return rmp(g), rmp(a), rmp(v)


def smoothstep(t):
    t = max(0.0, min(1.0, t))
    return t * t * (3.0 - 2.0 * t)


def start_pose_issues(position, joints, tolerance=0.002):
    """Reject invalid/multi-turn starting coordinates before any torque write.

    Current-based position mode supports multiple turns. Never modulo its
    encoder values in software: a goal on another turn can command a full turn.
    """
    values = list(position)
    if len(values) != len(joints):
        return ['joint count mismatch']
    problems = []
    for value, (name, _id, _sign, _low, _high) in zip(values, joints):
        # URDF limits constrain policy targets, not an unpowered starting pose.
        # goto_ready already recovers such poses by interpolating raw ticks.
        if not math.isfinite(float(value)) or abs(float(value)) > math.pi+tolerance:
            problems.append(f'{name}: {math.degrees(float(value)):+.1f}° '
                            '(단일 회전 좌표 범위 밖 · 회전수 기준 확인 필요)')
    return problems


def startup_tick_targets(start, goal, blend):
    """goto_ready's raw-tick interpolation; never clip the initial pose."""
    if len(start)!=len(goal) or not math.isfinite(blend):
        raise ValueError('Invalid startup interpolation')
    s=max(0.,min(1.,blend))
    return [int(round(a+s*(b-a))) for a,b in zip(start,goal)]


def validate_policy_shape(session):
    if (len(session.get_inputs())!=1 or session.get_inputs()[0].shape[-1]!=107
            or len(session.get_outputs())!=1 or session.get_outputs()[0].shape[-1]!=14):
        raise ValueError('정책 입출력은 obs 107 → action 14여야 합니다.')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", default=None,
                     help="policy.onnx 경로 (같은 폴더에 policy.onnx.data 도 있어야 함). "
                          "생략하면 정책 추론 없이 action=0(READY 유지)으로 나머지 파이프라인만 돈다 "
                          "(IMU/모터/GPIO/타이밍 검증용, --zero-action 과 동일)")
    ap.add_argument("--zero-action", action="store_true",
                     help="--onnx 를 줬어도 정책 추론을 건너뛰고 action=0 으로 강제 (파이프라인만 검증)")
    ap.add_argument("--port", default="/dev/ttyUSB0")
    ap.add_argument("--current", type=int, default=700,
                     help="Goal Current 상한 (1 unit=2.69mA). 기본 700 = 1.88 A = 3.16 N·m 로 "
                          "심의 effort_limit 과 맞춘 값이다 — 낮추면 정책이 배운 토크를 "
                          "못 내고 무릎이 밀린다 (독스트링 참고). 발열/Overload 시에만 낮출 것")
    ap.add_argument("--pgain", type=int, default=LEG_P_MATCHED,
                     help=f"다리 10축 Position P Gain. 기본 {LEG_P_MATCHED} = 심의 "
                          f"stiffness 37.65 N·m/rad 와 같은 강성. 0 을 주면 펌웨어 "
                          f"기본값 800(=21.5 N·m/rad, 심의 57%%)을 그대로 둔다")
    ap.add_argument("--gyro-bias", type=float, default=GYRO_BIAS_DEFAULT,
                    help="자이로 z 바이어스(rad/s). 기본 0 — 실측상 무시할 수준이다.")
    ap.add_argument("--path-imu", action="store_true",
                    help="방향 오차를 자이로 z 적분으로 복원해 path_error 에 넣는다 "
                         "(기본은 [0,1,0] 상수). 회전·드리프트 보정용.")
    ap.add_argument("--dgain", type=int, default=0,
                     help="다리 10축 Position D Gain. 0 = 펌웨어 기본값 4700 유지. "
                          "머리 3축은 2026-08-09 계단응답으로 2000 이 최적이었다")
    ap.add_argument("--rampin", type=float, default=3.0, help="현재 자세->READY 램프인 시간(초)")
    ap.add_argument("--vx", type=float, default=0.0, help="전후 속도 명령 [-0.15, 0.15]")
    ap.add_argument("--vy", type=float, default=0.0, help="좌우 속도 명령 [-0.2, 0.2]")
    ap.add_argument("--wz", type=float, default=0.0, help="회전 명령 [-1.0, 1.0]")
    ap.add_argument("--action-lpf-alpha", type=float, default=None,
                     help="액션 1차 저역필터 계수 a_f=α·a_f_prev+(1-α)·a. 생략하면 "
                          "정책 옆의 policy.meta.json 에 적힌 값(=그 정책이 학습된 값)을 "
                          "쓰고, 그것도 없으면 0(끔). **학습 때 쓴 값과 같아야 한다** — "
                          "v36 처럼 필터를 학습 환경에 넣은 정책은 반드시 켜야 하고"
                          "(α=0.5), v35 처럼 무필터로 학습된 정책에 켜면 정지에서만 "
                          "이득이고 보행에서는 추종이 나빠진다 "
                          "(docs/reports/lowpass_2026-08-09.md 실험 A).")
    ap.add_argument("--lean-back", type=float, default=0.0, metavar="DEG",
                    help="몸통을 DEG 도 뒤로 젖혀 걷게 한다 (재학습 없는 무게중심 보정). "
                         "IMU 가 앞으로 기운 것처럼 관측을 돌려 정책이 스스로 젖히게 한다. "
                         "1 도 = 무게중심 약 1 mm 뒤. 실기가 앞으로 넘어질 때 2~6 부터.")
    ap.add_argument("--onnx-back", default=None, metavar="ONNX",
                    help="후진 전용 정책. vx < -0.02 가 되면 이 정책으로 바꾸고 "
                         "vx > -0.005 가 되면 --onnx 로 돌아온다. 두 정책의 READY·"
                         "스케일이 같아야 한다 (예: --onnx ~/v89/policy.onnx "
                         "--onnx-back ~/v90/policy.onnx).")
    ap.add_argument("--path-yaw-clip", type=float, default=0.0, metavar="RAD",
                    help="--path-imu 의 방위 오차를 ±RAD 에서 묶는다. 0 = 끔. "
                         "회전이 명령보다 느릴 때 오차가 쌓여 부호가 뒤집히는 것을 "
                         "막는다. 0.5 부터 시험.")
    ap.add_argument("--grav-src", choices=("fused", "accel"), default="fused",
                    help="projected_gravity 관측의 출처. fused=BNO055 GRV_DATA(0x2E, "
                         "융합이 분리한 중력만·기본), accel=생 가속도 정규화(예전 동작). "
                         "관측의 accelerometer 3칸은 어느 쪽이든 항상 생 가속도다.")
    ap.add_argument("--cmd-udp-port", type=int, default=None, metavar="PORT",
                    help="심(play_fixed_cmd.py --cmd-udp)이 보내는 속도 명령을 이 포트로 "
                         "받아서 --vx/--vy/--wz 대신 쓴다. 같은 조이스틱 입력으로 심과 "
                         "실기를 나란히 보려는 것. 패킷이 300 ms 끊기면 자동으로 정지 "
                         "명령이 되고, 패드 A 를 누르면 즉시 홀드로 빠진다.")
    ap.add_argument("--joy", nargs="?", const="/dev/input/js0", default=None,
                    metavar="DEV",
                    help="젯슨에 직접 꽂은 조이스틱으로 명령을 받는다 (기본 "
                         "/dev/input/js0). RT 를 당긴 동안만 명령이 나가고, 패드가 "
                         "끊기면 즉시 정지한다. --vx/--vy/--wz 나 --cmd-udp-port 와는 "
                         "같이 못 쓴다 — 명령원이 둘이면 어느 쪽이 이겼는지 알 수 없다. "
                         "붙이는 법은 bt_pad.py 참고.")
    ap.add_argument("--joy-map", default=None, metavar="k=n,…",
                    help="조이스틱 버튼 번호 덮어쓰기 (estop=0,start=11,…). "
                         "기본은 버튼 개수를 보고 자동으로 고른다")
    ap.add_argument("--joy-no-deadman", action="store_true",
                    help="RT 를 안 잡아도 명령이 나간다 (권하지 않는다)")
    ap.add_argument("--seconds", type=float, default=20.0, help="정책 루프 실행 시간(초), 0=종료할 때까지")
    ap.add_argument("--dry-run", action="store_true", help="모터/IMU 안 건드리고 로드만 확인")
    ap.add_argument("--command-protocol", choices=("legacy", "v2"), default="legacy")
    ap.add_argument("--command-peer", help="수신할 데스크톱 IP (v2 운용 시 권장)")
    ap.add_argument("--command-timeout", type=float, default=0.3)
    ap.add_argument("--ops-log-root", default=os.path.expanduser("~/rl_logs/sessions"))
    ap.add_argument("--session-tag", default="", help="바닥·전원·실험 목적 등 조건 메모")
    ap.add_argument("--gui-confirmed", action="store_true",
                    help="관제 UI에서 사람이 배터리와 지지 상태를 확인한 실행")
    args = ap.parse_args()
    if args.action_lpf_alpha is not None and not 0 <= args.action_lpf_alpha < 1:
        ap.error('--action-lpf-alpha must be in [0,1)')
    if not 1 <= args.current <= 1193 or not 0 <= args.pgain <= 16383 or not 0 <= args.dgain <= 16383:
        ap.error('current/P/D register range error')

    # 명령원은 하나여야 한다. 고정 명령과 조이스틱을 같이 주면 매 스텝 조이스틱이
    # command[:3] 을 덮어써서 --vx 가 조용히 무시된다 — 로그만 보고는 왜 안 갔는지
    # 알 수 없다. 기본값 0 과 "직접 0 을 준 것" 을 구분해야 하므로 argv 를 본다.
    if args.joy is not None:
        given = [f for f in ("--vx", "--vy", "--wz")
                 if any(a == f or a.startswith(f + "=") for a in sys.argv)]
        if given:
            ap.error(f"--joy 와 {'/'.join(given)} 는 같이 못 쓴다. "
                     f"조이스틱을 쓰려면 속도 인자를 빼고, 고정 명령으로 돌리려면 "
                     f"--joy 를 빼라.")
        if args.cmd_udp_port is not None:
            ap.error("--joy 와 --cmd-udp-port 는 같이 못 쓴다. 조이스틱을 젯슨에 "
                     "직접 꽂았으면 --joy, 심에서 중계받으려면 --cmd-udp-port 다.")

    zero_action = args.zero_action or args.onnx is None
    lean_R = lean_back_rotation(args.lean_back) if args.lean_back else None
    if lean_R is not None:
        print(f"[rl_walk] 몸통 뒤로 젖힘 보정 {args.lean_back:+.1f}° "
              f"(무게중심 약 {args.lean_back:.1f} mm 뒤로)")
    sess = None
    if args.onnx is not None:
        sess = ort.InferenceSession(args.onnx, providers=["CPUExecutionProvider"])
        validate_policy_shape(sess)
        print(f"[rl_walk] 정책 로드: {args.onnx}")
    if args.onnx_back is not None and args.onnx is None:
        ap.error("--onnx-back 은 --onnx 와 같이 써야 한다")

    # 저역필터 계수는 **정책마다 다르다**(학습 환경에 넣었는지에 따라). 손으로
    # 매번 맞춰 주면 언젠가 깜빡하고 조용히 train/test 불일치가 나므로, 정책 옆
    # policy.meta.json 에 적어두고 그걸 기본값으로 읽는다. CLI 로 주면 그게 이긴다.
    meta = {}
    if args.onnx is not None:
        meta_path = os.path.join(os.path.dirname(os.path.abspath(args.onnx)), "policy.meta.json")
        if os.path.exists(meta_path):
            with open(meta_path) as f:
                meta = json.load(f)
    # v37 부터 알파가 **명령 크기에 따라 갈린다** (정지 0.7 / 보행 0.0). 시뮬의
    # joystick_env._pre_physics_step 과 같은 공식으로 섞는다:
    #   t = smoothstep(clamp((‖cmd‖ - lo) / (hi - lo), 0, 1))
    #   alpha = a_still + (a_move - a_still) * t
    # 명령이 고정이면 한 번만 계산하면 된다. --cmd-udp-port 로 명령이 매 스텝
    # 바뀌면 아래 _alpha_for() 로 루프 안에서 다시 구한다.
    sess_back, meta_back = None, {}
    if args.onnx_back is not None:
        sess_back = ort.InferenceSession(args.onnx_back, providers=["CPUExecutionProvider"])
        validate_policy_shape(sess_back)
        mp = os.path.join(os.path.dirname(os.path.abspath(args.onnx_back)), "policy.meta.json")
        if os.path.exists(mp):
            with open(mp) as f:
                meta_back = json.load(f)
        # 두 정책이 관측·목표각을 같은 기준으로 읽어야 중간에 갈아 끼울 수 있다.
        bad = []
        for k in ("action_scale", "dof_vel_scale", "max_motor_velocity", "lock_head_joints"):
            if meta.get(k) != meta_back.get(k):
                bad.append(f"{k}: {meta.get(k)} vs {meta_back.get(k)}")
        ra, rb = meta.get("ready_joint_pos") or {}, meta_back.get("ready_joint_pos") or {}
        if not ra or set(ra) != set(rb) or max(abs(ra[n] - rb[n]) for n in ra) > 1e-4:
            bad.append("ready_joint_pos 가 다르다")
        if args.action_lpf_alpha is None:
            for k in ("action_lowpass_alpha", "action_lowpass_alpha_standstill"):
                if meta.get(k) != meta_back.get(k):
                    bad.append(f"{k}: {meta.get(k)} vs {meta_back.get(k)} "
                               f"(둘 다 같은 값을 쓰려면 --action-lpf-alpha 로 직접 준다)")
        for name, sx in (("onnx", sess), ("onnx-back", sess_back)):
            shp = sx.get_inputs()[0].shape
            if shp[-1] != 107:
                bad.append(f"{name} 관측 차원 {shp[-1]} != 107")
        if bad:
            print("[rl_walk] !! --onnx-back 정책이 --onnx 와 맞지 않는다:")
            for b in bad:
                print(f"           {b}")
            sys.exit(2)
        print(f"[rl_walk] 후진 정책 로드: {args.onnx_back} "
              f"(vx < {BACK_ENTER_VX} 에서 켜고 vx > {BACK_LEAVE_VX} 에서 끈다)")
    if args.path_yaw_clip > 0.0:
        if not args.path_imu:
            ap.error("--path-yaw-clip 은 --path-imu 와 같이 써야 한다")
        print(f"[rl_walk] 방위 오차 끈 ±{args.path_yaw_clip:.2f} rad "
              f"(±{math.degrees(args.path_yaw_clip):.0f}도)")

    a_move = float(meta.get("action_lowpass_alpha", 0.0))
    a_still = float(meta.get("action_lowpass_alpha_standstill", a_move))
    blend_lo, blend_hi = meta.get("action_lowpass_blend", [0.01, 0.05])
    cmd_norm = float(np.linalg.norm([args.vx, args.vy, args.wz]))
    _t = min(1.0, max(0.0, (cmd_norm - blend_lo) / max(blend_hi - blend_lo, 1e-6)))
    _t = _t * _t * (3.0 - 2.0 * _t)
    alpha_auto = a_still + (a_move - a_still) * _t

    def _alpha_for(cmd3):
        """이 명령 크기에서 쓸 저역통과 알파 (시뮬 _pre_physics_step 과 같은 식)."""
        n = float(np.linalg.norm(cmd3))
        t = min(1.0, max(0.0, (n - blend_lo) / max(blend_hi - blend_lo, 1e-6)))
        t = t * t * (3.0 - 2.0 * t)
        return a_still + (a_move - a_still) * t

    # CLI 로 알파를 직접 준 경우엔 명령이 바뀌어도 그 값을 유지한다.
    args.action_lpf_alpha_auto = args.action_lpf_alpha is None
    # READY 를 메타에서 덮어쓴다 (관측 기준점이라 어긋나면 전 관절이 밀린다).
    _r = _ready_from_meta(meta)
    if _r is not None:
        READY_ARR[:] = _r

    if args.action_lpf_alpha is None:
        args.action_lpf_alpha = alpha_auto
        if meta:
            src = (f"policy.meta.json ({meta.get('run', '?')}: 정지 {a_still} / 보행 "
                   f"{a_move}, ‖cmd‖={cmd_norm:.3f})")
        else:
            src = "meta 없음 -> 0"
    else:
        src = "CLI"
        if meta and abs(alpha_auto - args.action_lpf_alpha) > 1e-9:
            print(f"[rl_walk] !! 경고: 이 명령에서 학습 시 알파는 {alpha_auto:.2f} 인데 "
                  f"{args.action_lpf_alpha} 로 돌린다 — 학습/배포 불일치다.")
    print(f"[rl_walk] 액션 저역필터 α={args.action_lpf_alpha:.3f} ({src})")

    # ── 나머지 배포 계약도 메타에서 받는다 ─────────────────────────────────
    # READY 는 위에서 _ready_from_meta() 가 이미 덮었다. 스케일 3개는 지금까지
    # 전 계열이 같은 값이었지만 정책마다 바뀔 수 있는 값이라 같이 받는다.
    # globals() 로 쓰는 이유: READY_ARR 을 위에서 이미 참조해 global 선언을 못 건다.
    for key, name in (("action_scale", "ACTION_SCALE"),
                      ("dof_vel_scale", "DOF_VEL_SCALE"),
                      ("max_motor_velocity", "MAX_MOTOR_VEL")):
        if meta.get(key) is not None:
            cur = globals()[name]
            if abs(float(meta[key]) - cur) > 1e-9:
                print(f"[rl_walk] {name} {cur} -> {meta[key]} (meta)")
            globals()[name] = float(meta[key])
    if meta.get("lock_head_joints") is False:
        print("[rl_walk] !! 경고: 이 정책은 lock_head_joints=false 로 학습됐는데 "
              "이 스크립트는 머리를 항상 READY 로 고정한다 — 학습/배포 불일치다.")

    if zero_action:
        print("[rl_walk] !! zero-action 모드 — 정책 추론 없음. action=0 (READY 유지). "
              "IMU/모터/GPIO/타이밍 파이프라인만 검증한다.")

    if args.dry_run:
        print("[dry-run] 모터/IMU/GPIO 를 열지 않았다. ONNX 로드만 확인했다.")
        return

    if not args.gui_confirmed and not sys.stdin.isatty():
        raise SystemExit(
            "TTY 가 아니다. 로봇이 걷는 동작이라 사람이 보고 있어야 한다.\n"
            "  ssh -t parksuho@192.168.137.7 'python3 ~/rl_walk.py ...'")

    print("\n⚠️  로봇이 매달려 있는지(발이 바닥에 안 닿는지) 확인할 것. "
          "바닥에 세우면 넘어진다.")
    if not args.gui_confirmed and input("   매달려 있으면 'go' 입력: ").strip().lower() != "go":
        print("취소했다.")
        return

    # 명령 수신기를 **모터 토크를 켜기 전에** 연다. 포트가 이미 물려 있거나
    # 하면 여기서 죽는데, 그때 로봇은 아직 아무것도 안 한 상태여야 한다.
    cmd_rx = None
    cmd_src = "심 중계" if args.cmd_udp_port is not None else "조이스틱"
    if args.cmd_udp_port is not None:
        from cmd_udp import CommandReceiver
        cmd_rx = CommandReceiver(port=args.cmd_udp_port, protocol=args.command_protocol,
                                 peer=args.command_peer, timeout=args.command_timeout)
        print(f"[rl_walk] 명령을 UDP {args.cmd_udp_port} 에서 받는다 — "
              f"--vx/--vy/--wz 는 무시된다. 패킷이 오기 전까지는 정지 명령이다.")
    elif args.joy is not None:
        # joy_local.JoystickCommand 는 CommandReceiver 와 같은 인터페이스
        # (get / stale / estopped / stats / close) 라 아래 루프는 그대로다.
        from joy_local import JoystickCommand, default_buttons
        if not os.path.exists(args.joy):
            raise SystemExit(f"{args.joy} 이 없다. 패드를 먼저 붙일 것:  "
                             f"python3 ~/bt_pad.py")
        btn = default_buttons(args.joy)
        if args.joy_map:
            for part in args.joy_map.split(","):
                k, _, v = part.partition("=")
                if k.strip() in btn and v.strip().isdigit():
                    btn[k.strip()] = int(v)
        cmd_rx = JoystickCommand(dev=args.joy, buttons=btn,
                                 deadman=not args.joy_no_deadman)
        print(f"[rl_walk] 명령을 조이스틱 {args.joy} 에서 받는다 — "
              f"RT 를 당긴 동안만 움직인다. A 를 누르면 즉시 홀드.")

    hwi = HWI(port=args.port, current_limit=args.current,
              leg_p=args.pgain or None, leg_d=args.dgain or None)
    imu = Imu()
    feet = FeetContacts()

    def stop(*_):
        _hold["stop"] = True
    for s in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(s, stop)

    def estop_watcher():
        """콘솔에 sss + 엔터 -> 비상정지. Ctrl+C 못 먹거나 다른 터미널에서 보고 있을 때 대비."""
        while not _hold["stop"]:
            try:
                line = sys.stdin.readline()
            except Exception:
                return
            if not line:
                return
            if line.strip().lower() == "sss":
                print("\n[rl_walk] !! 비상정지 (sss) — 즉시 홀드한다", flush=True)
                _hold["stop"] = True
                return
    threading.Thread(target=estop_watcher, daemon=True).start()

    run_log = None
    arm_attempted = False
    try:
        run_log = SessionLog(args.ops_log_root, "robot", {
            "tag": args.session_tag, "policy": file_identity(args.onnx),
            "policy_back": file_identity(args.onnx_back), "policy_meta": meta,
            "policy_meta_back": meta_back, "runtime": file_identity(__file__),
            "hwi": file_identity(os.path.join(os.path.dirname(__file__), "rustypot_hwi.py")),
            "calibrations": {n: file_identity(os.path.expanduser("~/" + n))
                             for n in ("joint_calibration.json", "imu_calibration.json")
                             if os.path.exists(os.path.expanduser("~/" + n))},
            "joint_order": list(NAMES), "control_hz": CONTROL_HZ,
            "command_protocol": args.command_protocol, "command_peer": args.command_peer,
            "argv": sys.argv, "units": "SI; joint angles rad, timestamps monotonic ns",
            "observation": "raw 107 values in rl_walk assembly order; ONNX includes normalization",
        })
        print(f"[rl_walk] 운용 세션: {run_log.path}", flush=True)
        run_log.record("event", event="preflight")
        start_pos = np.array(hwi.get_present_positions(), dtype=np.float32)
        issues = start_pose_issues(start_pos, [BY_NAME[n] for n in NAMES])
        if issues:
            run_log.record('event', event='preflight_rejected', issues=issues, register_writes=0)
            raise RuntimeError('토크를 켜지 않았습니다. 시작 관절의 회전수 좌표가 유효하지 않습니다. '
                               '몸통을 지지하고 자세/회전수 기준을 확인하세요.\n' + '\n'.join(issues))

        # 지금 자세가 이 정책의 READY 와 얼마나 다른가. goto_ready 를 **다른**
        # 정책으로 돌려 놓고 이걸 켜면 램프인이 그 차이를 3 초에 메우면서
        # 로봇을 확 주저앉힌다. goto_ready 는 인자를 안 주면 '메타가 가장
        # 최근인' 정책을 고르므로, 정책을 새로 뽑을 때마다 그 선택이 바뀐다
        # — 조용히 어긋나기 딱 좋은 자리라 여기서 눈에 보이게 만든다.
        _dd = np.degrees(start_pos - READY_ARR)
        _big = [(n, v) for n, v in zip(NAMES, _dd) if abs(v) > 15.0]
        if _big:
            print(f"[rl_walk] 시작 자세가 이 정책의 READY 와 다르다 "
                  f"(최대 {max(_dd, key=abs):+.1f}°) — 램프인 {args.rampin:.1f}초 동안 메운다:")
            for n, v in sorted(_big, key=lambda x: -abs(x[1]))[:6]:
                print(f"           {n:16} {v:+7.1f}°")
            print(f"           로봇이 쓰러져 있으면 정상이다. 서 있는데 이게 뜨면 "
                  f"goto_ready 를 다른 정책으로 돌린 것이다 — "
                  f"goto_ready.py --policy <이 정책 폴더> 로 다시 할 것.")

        # 토크를 켜기 **전에** 전압부터 본다. 무부하에서도 낮으면 부하가 걸리는
        # 순간 규격 밖으로 떨어진다 — 2026-08-12 에 무부하 11.3 V 로 시작해
        # 2 초 만에 8.7 V 로 무너졌다. 무부하 11.3 은 3S 리포로 치면 셀당
        # 3.77 V, 이미 절반쯤 쓴 상태였다.
        _vb = hwi.io.sync_read_raw_data(LEG_IDS, 144, 2)
        v0 = [(b[0] | (b[1] << 8)) / 10.0 for b in _vb if len(b) == 2]
        if v0:
            print(f"[rl_walk] 무부하 전압 {min(v0):.1f}~{max(v0):.1f} V")
            if min(v0) < BROWNOUT_V + 1.5:
                print(f"[rl_walk] !! 경고: 무부하에서 이미 {min(v0):.1f} V 다. 보행 중 다리 "
                      f"10축 합계가 순간 5 A 를 넘으므로 곧 {BROWNOUT_V:.1f} V 아래로 "
                      f"떨어진다. 충전하거나 파워서플라이 전류한계를 올리고 다시 할 것.")

        arm_attempted = True
        hwi.arm()
        # 전류 상한을 **토크로 환산해서** 찍는다. 암페어만 보면 심의 effort_limit
        # 과 비교할 수가 없어서, 2026-08-12 까지 실기가 심의 42 % 토크로 도는 걸
        # 아무도 눈치채지 못했다. τ = 1.96·(I − 0.27), robot_cfg.py 와 같은 식.
        amp = args.current * 2.69 / 1000.0
        tau = 1.96 * max(amp - 0.27, 0.0)
        sim_tau = float(meta.get("effort_limit") or SIM_EFFORT_LIMIT)
        print(f"[rl_walk] 토크 켬 14축 · 전류 상한 {amp:.2f} A -> {tau:.2f} N·m "
              f"(심 effort_limit {sim_tau:.2f} N·m 의 {100*tau/sim_tau:.0f} %)")
        if tau < 0.9 * sim_tau:
            print(f"[rl_walk] !! 경고: 실기 토크가 심보다 {sim_tau/max(tau,1e-6):.1f}배 작다. "
                  f"정책은 {sim_tau:.2f} N·m 를 쓸 수 있다고 배웠다 — 체중을 받는 순간 "
                  f"무릎이 밀린다. --current {int((sim_tau/1.96 + 0.27)*1000/2.69)} 로 맞출 것.")

        # 게인은 **써 놓고 끝내지 않고 다시 읽어서** 확인한다. 모드 전환이
        # 게인을 덮으므로 (rustypot_hwi 주석 참고) 순서가 어긋나면 조용히
        # 무효가 되는데, 읽어 보지 않으면 그걸 알 방법이 없다.
        gains = hwi.read_leg_gains()
        ps = [p for p, _d in gains if p is not None]
        if ps:
            lo, hi = min(ps), max(ps)
            kp = joint_stiffness(lo)
            tag = f"{lo}" if lo == hi else f"{lo}~{hi} (축마다 다르다!)"
            print(f"[rl_walk] 다리 P gain {tag} -> 관절강성 {kp:.1f} N·m/rad "
                  f"(심 stiffness {SIM_STIFFNESS:.2f} 의 {100*kp/SIM_STIFFNESS:.0f} %)"
                  f" · D gain {gains[0][1]}")
            if args.pgain and lo != args.pgain:
                print(f"[rl_walk] !! 경고: --pgain {args.pgain} 을 걸었는데 실제로는 {lo} 이다 "
                      f"— 모드 전환이 덮었을 수 있다.")
            # 강성이 크게 어긋나면 정책이 명령한 위치에 실제 관절이 못 간다.
            if abs(kp - SIM_STIFFNESS) > 0.15 * SIM_STIFFNESS:
                print(f"[rl_walk] !! 경고: 실기 관절이 심보다 "
                      f"{SIM_STIFFNESS/max(kp,1e-6):.2f}배 무르다 — 같은 부하에서 그만큼 "
                      f"더 밀린다. --pgain {LEG_P_MATCHED} 로 맞출 것.")
        # 전류 상한이 만드는 **포화 각도** — 이 각도를 넘는 오차는 토크가 더
        # 안 늘어난다. 350 틱일 때 겨우 4.9° 였다.
        if ps:
            sat_deg = math.degrees(args.current / (lo / 128.0) * TICK_RAD)
            print(f"[rl_walk] 위치오차 {sat_deg:.1f}° 를 넘으면 전류 상한에 포화한다 "
                  f"(그 너머는 오차가 커져도 토크가 안 는다)")

        # 1) 램프인: 현재 자세 -> READY.
        start_ticks = hwi.io.sync_read_present_position(IDS)
        if len(start_ticks)!=len(IDS):
            raise RuntimeError('READY 보간 시작 위치 읽기 실패')
        issues=start_pose_issues([rad_of(n,p) for n,p in zip(NAMES,start_ticks)],
                                 [BY_NAME[n] for n in NAMES])
        if issues:
            raise RuntimeError('READY 시작 회전수 좌표 확인 필요: '+'; '.join(issues))
        ready_ticks=[tick_of(n,float(v)) for n,v in zip(NAMES,READY_ARR)]
        ramp_duration=max(args.rampin,1.5*max(abs(b-a) for a,b in zip(start_ticks,ready_ticks))*TICK_RAD/MAX_MOTOR_VEL)
        print(f"[rl_walk] 현재 tick에서 {ramp_duration:.1f}s 보간 -> READY 자세")
        run_log.record('event',event='ready_ramp',start_ticks=list(start_ticks),goal_ticks=ready_ticks,
                       requested_duration_s=args.rampin,duration_s=ramp_duration)
        stalled_since=[None]*len(IDS)
        ramp_step=0
        t0 = time.monotonic()
        while not _hold["stop"]:
            if cmd_rx is not None and cmd_rx.estopped:
                _hold['stop'] = True
                break
            u = (time.monotonic() - t0) / max(ramp_duration, 1e-6)
            if u >= 1.0:
                break
            s = smoothstep(u)
            want=startup_tick_targets(start_ticks,ready_ticks,s)
            hwi.io.sync_write_goal_position(IDS,want)
            ramp_step+=1
            if ramp_step%5==0:
                actual=hwi.io.sync_read_present_position(IDS)
                if len(actual)!=len(IDS):raise RuntimeError('READY 중 관절 위치 읽기 실패')
                now=time.monotonic()
                for k,(p,g) in enumerate(zip(actual,want)):
                    if abs(p-g)>120:
                        if stalled_since[k] is None:stalled_since[k]=now
                        elif now-stalled_since[k]>1.0:raise RuntimeError(f'READY 중 {NAMES[k]} 추종 오차 지속 · 현재 위치 홀드')
                    else:stalled_since[k]=None
            time.sleep(DT)
        if not _hold["stop"]:
            hwi.set_position_vec(READY_ARR)
            time.sleep(0.3)

        # 2) 정책 루프 상태 초기화 (env reset과 동일).
        last_act = np.zeros(14, dtype=np.float32)
        last_last_act = np.zeros(14, dtype=np.float32)
        last_last_last_act = np.zeros(14, dtype=np.float32)
        motor_targets = READY_ARR.copy()
        imitation_i = 0
        command = np.array([args.vx, args.vy, args.wz, 0, 0, 0, 0], dtype=np.float32)
        _cmd_seen = False
        using_back = False
        back_switches = 0
        action_filt = np.zeros(14, dtype=np.float32)  # EMA 저역필터 상태 (--action-lpf-alpha)

        # 무필터로 학습된 정책(v35 등)에 필터를 켠 채 보행 명령을 주면 추종이
        # 나빠진다 (실험 A). 학습 때부터 필터가 있던 정책(v36)에는 해당 없다.
        if (args.action_lpf_alpha > 0 and meta.get("action_lowpass_alpha") is None
                and np.linalg.norm(command[:3]) > STANDSTILL_HOLD_THRESH):
            print(f"[rl_walk] !! 경고: 이 정책이 필터로 학습됐는지 알 수 없는데(meta 없음) "
                  f"α={args.action_lpf_alpha} 로 보행 명령을 준다 — 무필터 학습 정책이면 "
                  f"추종이 나빠진다 (lowpass_2026-08-09.md 실험 A).")

        print(f"[rl_walk] 정책 시작 — cmd=({args.vx:+.2f},{args.vy:+.2f},{args.wz:+.2f}) "
              f"· Ctrl+C 로 즉시 정지")
        kept = rotate_log()
        if kept:
            print(f"[rl_walk] 직전 로그 보관: {kept}")
        log_f = open(LOG_PATH, "w", newline="")
        log_w = csv.writer(log_f)
        # 액션->하드웨어 파이프라인의 **모든 단계**를 남긴다. 어느 한 단계라도
        # 빼면 나중에 되짚어 복원해야 하고, 그 복원에서 틀리기 쉽다
        # (2026-08-10: 클램프 전/후 목표를 혼동해 두 번 오진).
        #   action -> actf(저역필터) -> tgt(READY+scale, 머리고정)
        #          -> mtgt(속도제한 클립) -> goal(tick_of URDF 클램프, 실제 전송값)
        log_w.writerow(
            ["t", "step", "dt", "imitation_i",
             "ms_imu", "ms_read", "ms_infer", "ms_write", "ms_total",
             # --path-imu 상태. 켰는지조차 로그로 확인할 수 없었다 (2026-08-18).
             "path_yaw_err", "gyro_bias"]
            + [f"pos_{n}" for n in NAMES] + [f"vel_{n}" for n in NAMES]
            + [f"action_{n}" for n in NAMES] + [f"actf_{n}" for n in NAMES]
            + [f"tgt_{n}" for n in NAMES] + [f"mtgt_{n}" for n in NAMES]
            + [f"goal_{n}" for n in NAMES]
            + [f"cur_{n}" for n in LEG_NAMES] + [f"pwm_{n}" for n in LEG_NAMES]
            + [f"tqen_{n}" for n in LEG_NAMES] + [f"err_{n}" for n in LEG_NAMES]
            + [f"volt_{n}" for n in LEG_NAMES] + [f"temp_{n}" for n in LEG_NAMES]
            + ["contact_l", "contact_r", "gyro_x", "gyro_y", "gyro_z",
               "accel_x", "accel_y", "accel_z", "proj_grav_x", "proj_grav_y", "proj_grav_z",
               "phase_cos", "phase_sin",
               # 실제로 쓴 명령. 2026-08-10: 심은 걷는데 실기는 안 걷는 걸
               # 추적하려는데 명령이 안 남아 있어서 원인을 못 좁혔다.
               "cmd_vx", "cmd_vy", "cmd_wz", "cmd_stale",
               # --onnx-back 이 켜져 있을 때 이 스텝을 후진 정책이 냈는지 (2026-09-17)
               "policy_back"])
        max_delta = MAX_MOTOR_VEL * DT

        # 로그 옆에 실행 조건을 통째로 남긴다. CSV 만 나중에 봐도 어떤 정책·
        # 어떤 상한·어떤 상수로 돈 건지 되짚을 수 있어야 갭 비교가 가능하다.
        side = {
            "deployment_registers": deployment_registers(hwi),
            "started": time.strftime("%Y-%m-%d %H:%M:%S"),
            "onnx": os.path.abspath(args.onnx) if args.onnx else None,
            "policy_meta": meta,
            "command": {"vx": args.vx, "vy": args.vy, "wz": args.wz},
            "action_lpf_alpha": args.action_lpf_alpha,
            "grav_src": args.grav_src,
            "lean_back_deg": args.lean_back,
            "onnx_back": os.path.abspath(args.onnx_back) if args.onnx_back else None,
            "policy_meta_back": meta_back or None,
            # --path-imu 를 켰는지가 안 남아서 2026-09-18 에 path_yaw_err 칼럼이
            # 0 이 아닌 걸로 역추론해야 했다. 플래그 자체를 남긴다.
            "path_imu": bool(args.path_imu),
            "path_yaw_clip": args.path_yaw_clip,
            "gyro_bias": args.gyro_bias,
            "current_limit_ticks": args.current,
            "current_limit_A": args.current * 2.69 / 1000.0,
            # 실제로 서보에서 읽어 온 값이다 (명령값이 아니라). 모드 전환이
            # 게인을 덮을 수 있어서 명령값을 남기면 거짓말이 된다.
            "leg_p_gain": [p for p, _d in gains],
            "leg_d_gain": [d for _p, d in gains],
            "joint_stiffness_Nm_rad": joint_stiffness(gains[0][0]) if gains[0][0] else None,
            "sim_stiffness_Nm_rad": SIM_STIFFNESS,
            "torque_ceiling_Nm": 4.1 * (args.current * 2.69 / 1000.0) / 2.3,
            "constants": {
                "ACTION_SCALE": ACTION_SCALE, "DOF_VEL_SCALE": DOF_VEL_SCALE,
                "MAX_MOTOR_VEL": MAX_MOTOR_VEL, "GAIT_PERIOD_STEPS": GAIT_PERIOD_STEPS,
                "CONTROL_HZ": CONTROL_HZ, "STANDSTILL_HOLD_THRESH": STANDSTILL_HOLD_THRESH,
                "max_delta_rad": float(max_delta),
            },
            "ready_joint_pos": {n: float(v) for n, v in zip(NAMES, READY_ARR)},
            "contract_source": "policy.meta.json" if meta.get("ready_joint_pos") else "rl_walk.py 하드코딩",
            "joint_order": list(NAMES),
            "leg_order": list(LEG_NAMES),
            "urdf_limits_deg": {n: [math.degrees(BY_NAME[n][3]), math.degrees(BY_NAME[n][4])]
                                for n in NAMES},
            "shutdown_mask": list(hwi.shutdown_mask),
            "imu_axis_matrix": imu.axis_matrix,
            "imu_calib_stat": imu._rd(0x35, 1)[0],
            "notes": "각도는 전부 rad(URDF 관절각). 파이프라인 단계: "
                     "action -> actf(저역필터) -> tgt(READY+scale, 머리고정) -> "
                     "mtgt(속도제한) -> goal(URDF 클램프, 실제 전송). "
                     "err/volt/temp 는 느린 주기로 읽고 사이는 직전 값 유지. "
                     "머리 4축 pos/vel 은 안 읽는다(lock_head_joints) — READY/0 으로 채운 값.",
        }
        with open(os.path.splitext(LOG_PATH)[0] + ".meta.json", "w") as _sf:
            json.dump(side, _sf, ensure_ascii=False, indent=1)
        run_log.record("configuration", **side)

        t_start = time.monotonic()
        step = 0
        over_budget_count = 0
        over_budget_worst = 0.0
        t_window0 = time.monotonic()
        nonfatal_seen = set()
        fatal_pending = None
        # --path-imu 상태. 로봇 방향은 자이로 z 적분, 경로 방향은 명령 적분.
        robot_yaw = 0.0
        path_yaw = 0.0
        gyro_bias = args.gyro_bias
        path_err_arr = PATH_ERROR_FIXED
        path_yaw_err = 0.0
        tqen = [1] * len(LEG_NAMES)
        leg_err = [0] * len(LEG_NAMES)
        # 전압/온도는 초 단위로만 변하니 느린 주기로 읽고 사이에는 직전 값을 쓴다.
        volts = [0.0] * len(LEG_NAMES)
        temps = [0] * len(LEG_NAMES)
        # 100(2초) 이었는데 25(0.5초) 로 당겼다 — 브라운아웃 가드가 여기 붙어
        # 있어서다. 2026-08-12 에 전원이 2 초 만에 무너졌는데 2 초 주기로는
        # 그걸 한 번 읽고 끝난다. SyncRead 3바이트×10축이 ~16 ms 라 25 스텝
        # 주기면 스텝당 0.6 ms, 20 ms 예산의 3 % 다.
        VOLT_PERIOD = 25
        # 2026-09-18: 두 느린 읽기의 **위상**을 어긋나게 둔다.
        #
        # VOLT_PERIOD 와 HW_ERR_PERIOD 가 둘 다 25 라 같은 스텝에 겹쳤다.
        # SyncRead 두 개(hw_error ~13ms + volt ~13ms)가 한 루프에 쌓여서
        # v88 로그 실측으로 그 스텝만 dt 46.0ms, 나머지는 20.2ms 였다
        # (25 스텝 = 0.53 초마다, 스파이크의 92 % 가 step%25==0).
        # 46ms 는 2.3 스텝을 통째로 날리는 것이고, 하필 사용자가 본
        # "회전 0.5 초 뒤 휙 돌며 넘어짐" 과 주기가 같다. 직진은 흡수되는데
        # 회전은 자세 여유가 없어 못 버틴다.
        #
        # 총 버스 부하는 그대로지만 **한 스텝 최대 지연이 절반**이 된다
        # (46ms 0.53초마다 -> 33ms 0.26초마다).
        VOLT_PHASE = 0
        HW_ERR_PHASE = 12
        brownout = 0
        voltage_sample_ns = None
        error_sample_ns = None
        goal_sent = READY_ARR.copy()
        ms = dict(imu=0.0, read=0.0, infer=0.0, write=0.0)
        t_prev = None
        prev_imu_sample_ns = None
        # 이 버스에서 hw_error SyncRead 하나가 ~16ms 다. 2026-08-09 로그 실측:
        # step%10==0 인 루프만 84.9ms, 나머지는 20.2ms 였다(전체의 10%, 100초 중
        # 25초 손실). 그 루프에서 read 를 4번 했기 때문이다 —
        #   get_fatal_errors() -> get_hw_errors() 2회(에러비트가 떠 있으면 재확인)
        #   + 아래에서 get_hw_errors() 또 2회.
        # 이제 루프당 read 는 1회고(confirm=False), 주기도 늘렸다. 과열/과부하는
        # 초 단위로 쌓이는 현상이라 0.5초에 한 번이면 충분하다.
        HW_ERR_PERIOD = 25
        # 위치+속도는 매 루프 필수(관측벡터에 직접 들어감) — 한 번의 SyncRead로 묶는다.
        # hw_error 는 안전 확인용이라 몇 루프에 한 번이면 충분하다.
        while not _hold["stop"] and (args.seconds<=0 or (time.monotonic() - t_start) < args.seconds):
            t0 = time.monotonic()

            if cmd_rx is not None:
                if not _cmd_seen and not cmd_rx.stale:
                    _cmd_seen = True
                    print(f"[rl_walk] ** {cmd_src} 첫 명령 도착 **", flush=True)
                if cmd_rx.estopped:
                    print("\n[rl_walk] !! 패드 A 비상정지 — 즉시 홀드한다", flush=True)
                    break
                # 워치독이 걸렸으면 get() 이 (0,0,0) 을 준다. command[3:] (머리
                # 4칸)는 학습에서 항상 0 이므로 건드리지 않는다.
                command[0], command[1], command[2] = cmd_rx.get()
                if args.action_lpf_alpha_auto:
                    args.action_lpf_alpha = _alpha_for(command[:3])

            if step % HW_ERR_PERIOD == HW_ERR_PHASE or fatal_pending is not None:
                error_sample_ns = time.monotonic_ns()
                # Shutdown 마스크에 걸린 에러(과열/전기충격/과부하)만 정지 사유다.
                # 마스크 밖 비트는 모터가 계속 도는 상태라 멈출 이유가 없다.
                #
                # 2026-08-09: 이 자리에서 Input Voltage(bit0) 를 보고 서보를
                # reboot 했었는데, 그 비트는 이 로봇 Shutdown 마스크에 없어서
                # 토크를 끊지도 않는 정보성 비트였다. 불필요한 복구가 보행 중
                # 1초에 한 번씩 400ms 씩 제어를 멈춰 로봇이 발을 구르며 주저앉는
                # 원인이 됐다. 이제 세지만 하고 넘어간다.
                # addr 64(torque_enable) ~ 70(hw_error) 은 7바이트 연속이라 한 번에
                # 읽는다. 토크가 런 중에 꺼지는지 보려는 것 — 2026-08-10 보행에서
                # left_knee 가 PWM/전류 0 으로 멈춰 서는 구간이 나왔다.
                blk = hwi.io.sync_read_raw_data(LEG_IDS, 64, 7)
                tqen = [b[0] for b in blk]
                leg_err = [b[6] for b in blk]
                # 치명 판정은 머리까지 포함해야 하므로 14축 이름 순서로 되돌린다.
                raw_err = [0] * 14
                for k, idx in enumerate(LEG_IDX):
                    raw_err[idx] = leg_err[k]
                fatal = hwi.mask_fatal(raw_err)
                if any(fatal):
                    if fatal_pending is None:
                        # 응답이 쪼개져 온 한 번의 오파싱으로 보행 중에 멈추면
                        # 그게 더 위험하다. 다음 루프에서 곧바로 다시 읽고,
                        # 같은 축이 두 번 연속일 때만 정지한다(확인을 한 루프
                        # 안에서 하지 않고 루프 사이로 나눈다 — 예산 때문에).
                        fatal_pending = fatal
                    else:
                        bad = [(n, e) for n, e, p in zip(NAMES, fatal, fatal_pending) if e and p]
                        fatal_pending = None
                        if bad:
                            print(f"[rl_walk] !! 치명 하드웨어 에러 {bad} — 정지한다")
                            break
                else:
                    fatal_pending = None
                if not nonfatal_seen:
                    nonfatal = [n for n, e in zip(NAMES, raw_err) if e]
                    if nonfatal:
                        nonfatal_seen = set(nonfatal)
                        print(f"[rl_walk] (참고) 비치명 에러 비트 — {sorted(nonfatal_seen)}. "
                              f"토크는 안 끊긴다. 보행 부하로 전압이 처진 흔적일 수 있다.")

            if step % VOLT_PERIOD == VOLT_PHASE:
                # addr 144(present_input_voltage, 2B) + 146(present_temperature, 1B)
                # 이 연속이라 3바이트 한 번에. 브라운아웃 이력이 있어 전압은
                # 갭 분석에 필요하고, 온도는 전류 상한을 올린 뒤 안전 확인용이다.
                vb = hwi.io.sync_read_raw_data(LEG_IDS, 144, 3)
                volts = [(b[0] | (b[1] << 8)) / 10.0 for b in vb]
                temps = [b[2] for b in vb]
                voltage_sample_ns = time.monotonic_ns()

                # ── 브라운아웃 가드 ────────────────────────────────────────
                # 2026-08-12: v46 런에서 t=2.0 s 에 전원이 11.3 V -> 8.7 V 로
                # 무너지고 끝까지 회복하지 않았다. XM430 최소 동작전압은 9.5 V
                # (Min Voltage Limit 레지스터 95) 라 그 아래에서는 규격 밖이다.
                # 그 상태의 로그는 전부 못 믿는다 — 실제로 무릎이 PWM 100 %
                # 포화인데 전류가 0.003 A 였고, 전 축 InputVoltage 에러가 떠
                # 있었다. 그걸 모르고 게인·전류상한·기구를 며칠 뒤졌다.
                # 그러니 여기서 멈춘다. 낮은 전압으로 계속 돌려 봐야 얻을
                # 데이터가 없고, 배터리만 더 망가진다.
                vlo = min(volts) if volts else 99.0
                if vlo < BROWNOUT_V:
                    brownout += 1
                    if brownout == 1:
                        print(f"\n[rl_walk] !! 전압 {vlo:.1f} V — 최소 동작전압 "
                              f"{BROWNOUT_V:.1f} V 아래다. {BROWNOUT_HOLD}회 연속이면 멈춘다.",
                              flush=True)
                    if brownout >= BROWNOUT_HOLD:
                        print(f"\n[rl_walk] !! 브라운아웃 정지: 전압 {vlo:.1f} V "
                              f"(축별 {['%.1f' % v for v in volts]})\n"
                              f"           이 아래에서는 명령해도 토크가 안 난다. "
                              f"배터리 충전/교체 또는 파워서플라이 전류한계를 볼 것 "
                              f"(다리 10축 합계가 순간 5 A 를 넘는다).", flush=True)
                        _hold["stop"] = True
                else:
                    brownout = 0

            # Read the observation sensors back to back after the slow diagnostic polls.
            joint_read_start_ns = time.monotonic_ns()
            leg_pos, leg_vel, leg_cur, leg_pwm = hwi.get_leg_pos_vel()
            joint_sample_ns = time.monotonic_ns()
            gyro, accel, grav = imu.read()
            imu_sample_ns = time.monotonic_ns()
            imu_dt = yaw_sample_interval(prev_imu_sample_ns, imu_sample_ns)
            prev_imu_sample_ns = imu_sample_ns
            ms["read"] = (joint_sample_ns - joint_read_start_ns) / 1e6
            ms["imu"] = (imu_sample_ns - joint_sample_ns) / 1e6

            # The policy observes only the ten leg motors. Head targets remain fixed.
            pos = READY_ARR.copy()
            vel = np.zeros(14, dtype=np.float32)
            pos[LEG_IDX] = leg_pos
            vel[LEG_IDX] = leg_vel
            contact = np.array(feet.get(), dtype=np.float32)

            if lean_R is not None:
                # 세 벡터를 같은 회전으로 돌려야 관측이 서로 모순되지 않는다.
                gyro = lean_R @ np.asarray(gyro, dtype=np.float64)
                accel = lean_R @ np.asarray(accel, dtype=np.float64)
                grav = lean_R @ np.asarray(grav, dtype=np.float64)
            if args.path_imu:
                if np.linalg.norm(command[:3]) <= STANDSTILL_HOLD_THRESH:
                    # 정지는 정지다 (2026-08-18, 사용자 결정).
                    #
                    # 래치(멈춘 순간 방향을 목표로 붙잡기)도 해 봤지만 사용자가
                    # "정지는 잘되는데 오차 때문에 발이 조금씩 돌아간다" 고 했다.
                    # 로봇은 실제로 안 도는데(35.9 초에 -7.3 도) 적분 오차만
                    # 쌓여서 정책이 헛되이 되돌리려 한 것이다. 명령이 없으면
                    # 따라갈 경로도 없으니 오차는 0 이 맞다.
                    robot_yaw = path_yaw = 0.0
                    path_err_arr = PATH_ERROR_FIXED
                    path_yaw_err = 0.0
                else:
                    robot_yaw = _wrap(robot_yaw + (float(gyro[2]) - gyro_bias) * imu_dt)
                    # 경로 방향은 **명령**을 적분한다 — 심의 path frame 과 같다.
                    path_yaw = _wrap(path_yaw + float(command[2]) * imu_dt)
                    path_yaw = leash_path_yaw(robot_yaw, path_yaw, args.path_yaw_clip)
                    ye = _wrap(robot_yaw - path_yaw)
                    path_err_arr = np.array(
                        [0.0, math.cos(ye), math.sin(ye)], dtype=np.float32)
                    path_yaw_err = ye

            joint_pos_rel = pos - READY_ARR
            joint_vel_scaled = vel * DOF_VEL_SCALE
            phase = 2.0 * math.pi * imitation_i / GAIT_PERIOD_STEPS
            imitation_phase = np.array([math.cos(phase), math.sin(phase)], dtype=np.float32)

            accel_arr = np.array(accel, dtype=np.float32)   # 관측 accelerometer 칸 = 생 센서값 (심의 lin_acc_b)
            grav_src = np.array(grav if args.grav_src == "fused" else accel, dtype=np.float32)
            grav_norm = np.linalg.norm(grav_src) or 1.0
            projected_gravity = -grav_src / grav_norm

            obs = np.concatenate([
                np.array(gyro, dtype=np.float32),
                accel_arr,
                command,
                joint_pos_rel,
                joint_vel_scaled,
                last_act,
                last_last_act,
                last_last_last_act,
                motor_targets,
                contact,
                imitation_phase,
                path_err_arr,
                projected_gravity,
            ]).astype(np.float32)
            assert obs.shape[0] == 107, f"obs 차원 {obs.shape[0]} != 107"
            if not np.isfinite(obs).all():
                run_log.record("event", event="fault", reason="nonfinite observation")
                break

            _td = time.monotonic()
            if zero_action:
                action = np.zeros(14, dtype=np.float32)
            else:
                if sess_back is not None:
                    nb = choose_back_policy(using_back, float(command[0]))
                    if nb != using_back:
                        back_switches += 1
                        print(f"[rl_walk] t={time.monotonic()-t_start:6.2f}s 정책 전환 -> "
                              f"{'후진' if nb else '전진'} (vx={command[0]:+.3f})", flush=True)
                        using_back = nb
                active = sess_back if using_back else sess
                action = active.run(None, {"obs": obs.reshape(1, 107)})[0].reshape(14)
            ms["infer"] = (time.monotonic() - _td) * 1e3
            if not np.isfinite(action).all():
                run_log.record("event", event="fault", reason="nonfinite action")
                break

            # 액션 저역필터 (docs/reports/lowpass_2026-08-09.md 실험 A). alpha=0이면
            # action_filt == action 그대로라 no-op. last_act(obs 이력)은 v35가 학습
            # 때 겪은 그대로 raw action 을 쓴다 — 필터는 target 계산에만 넣는다
            # (env 자체에 필터가 없는 v35 로는 이게 원 논문 실험 A 와 같은 구조).
            alpha = args.action_lpf_alpha
            action_filt = alpha * action_filt + (1.0 - alpha) * action

            target = READY_ARR + action_filt * ACTION_SCALE
            target[HEAD_IDX] = READY_ARR[HEAD_IDX]  # lock_head_joints=true

            motor_targets = np.clip(target, motor_targets - max_delta, motor_targets + max_delta)
            _te = time.monotonic()
            # 반환값 = tick_of 클램프까지 거쳐 **실제로 서보에 나간** 각도.
            goal_sent = np.array(hwi.set_position_vec(motor_targets), dtype=np.float32)
            goal_write_ns = time.monotonic_ns()
            _now = goal_write_ns / 1e9
            ms["write"] = (_now - _te) * 1e3
            _dt = (_now - t_prev) if t_prev is not None else 0.0
            t_prev = _now
            link = cmd_rx.snapshot() if hasattr(cmd_rx, "snapshot") else None
            run_log.record("control", step=step, t_s=_now-t_start,
                           command=command[:3].tolist(), link=link,
                           policy_back=using_back, obs=obs.tolist(), action=action.tolist(),
                           filtered_action=action_filt.tolist(), target=target.tolist(),
                           motor_target=motor_targets.tolist(), goal=goal_sent.tolist(),
                           position=pos.tolist(), velocity=vel.tolist(),
                           current=list(leg_cur), pwm=list(leg_pwm),
                           voltage=list(volts), temperature=list(temps), errors=list(leg_err),
                           imu_sample_ns=imu_sample_ns, joint_sample_ns=joint_sample_ns,
                           imu_integrate_dt_s=imu_dt, goal_write_ns=goal_write_ns,
                           voltage_sample_ns=voltage_sample_ns, error_sample_ns=error_sample_ns,
                           timing_ms=dict(ms, total=(_now-t0)*1000),
                           lpf_alpha=float(alpha), phase=int(imitation_i))
            if hasattr(cmd_rx, "set_status") and step % 5 == 0:
                cmd_rx.set_status(mode="ACTIVE" if np.linalg.norm(command[:3]) > 0.01 else "READY",
                                  policy="back" if using_back else "forward", step=step,
                                  policy_name=os.path.basename(os.path.dirname(args.onnx_back if using_back else args.onnx)) if args.onnx else 'READY',
                                  control_mode='ready' if zero_action else 'policy',
                                  applied_lpf=round(float(alpha),3),
                                  applied_pid=[ps[0] if ps else None, gains[0][1], args.current],
                                  yaw_error_deg=round(math.degrees(path_yaw_err),2),
                                  gravity=[round(float(x),4) for x in projected_gravity],
                                  torque_legs=int(sum(tqen)),
                                  # UI telemetry is compact; full precision remains in JSONL.
                                  position=[round(float(x),4) for x in pos],
                                  velocity=[round(float(x),3) for x in vel],
                                  gyro=[round(float(x),3) for x in gyro],
                                  goal=[round(float(x),4) for x in goal_sent],
                                  measured_joint_mask=[i in LEG_IDX for i in range(14)],
                                  current=[round(float(x),3) for x in leg_cur], voltage=list(volts), temperature=list(temps),
                                  errors=list(leg_err), joint_sample_ns=joint_sample_ns,
                                  voltage_sample_ns=voltage_sample_ns,
                                  accel=[round(float(x),3) for x in accel], contact=contact.tolist(),
                                  voltage_min=min(volts) if all(volts) else None,
                                  temperature_max=max(temps), loop_ms=(_now-t0)*1000,
                                  dropped_logs=run_log.dropped, log_error=run_log.error)
            log_w.writerow(
                [f"{_now-t_start:.4f}", step, f"{_dt:.4f}", imitation_i,
                 f"{ms['imu']:.2f}", f"{ms['read']:.2f}", f"{ms['infer']:.2f}",
                 f"{ms['write']:.2f}", f"{(_now-t0)*1e3:.2f}",
                 f"{path_yaw_err:.5f}", f"{gyro_bias:.5f}"]
                + list(pos) + list(vel)
                + list(action) + list(action_filt) + list(target) + list(motor_targets)
                + list(goal_sent)
                + list(leg_cur) + list(leg_pwm) + list(tqen) + list(leg_err)
                + list(volts) + list(temps)
                + [contact[0], contact[1], gyro[0], gyro[1], gyro[2],
                   accel_arr[0], accel_arr[1], accel_arr[2],
                   projected_gravity[0], projected_gravity[1], projected_gravity[2],
                   imitation_phase[0], imitation_phase[1],
                   command[0], command[1], command[2],
                   1 if (cmd_rx is not None and cmd_rx.stale) else 0,
                   1 if using_back else 0])

            if step % 25 == 0:
                # 2026-08-09 브라운아웃 때 로그가 0바이트였다 — open(...,"w") 가
                # 즉시 truncate 하는데 버퍼가 안 비워진 채 전원이 나가서다.
                # 0.5초마다 비워 두면 다음에 갑자기 죽어도 직전까지는 남는다.
                log_f.flush()

            last_last_last_act = last_last_act
            last_last_act = last_act
            last_act = action.astype(np.float32)
            imitation_i = (imitation_i + 1) % GAIT_PERIOD_STEPS
            if np.linalg.norm(command[:3]) <= STANDSTILL_HOLD_THRESH:
                # 정지 명령에서는 위상을 0에 묶는다(joystick_env.py standstill_hold) —
                # 안 묶으면 정지 중에도 관측의 imitation_phase 가 계속 돌아, 학습 때
                # 없던 입력이 된다(정지 성능 2.7배 개선 조건, 실기서도 필수).
                imitation_i = 0

            step += 1
            took = time.monotonic() - t0
            over_budget_count += 1 if took > DT else 0
            over_budget_worst = max(over_budget_worst, took - DT)
            if step % 50 == 0:
                hz = 50.0 / (time.monotonic() - t_window0) if step > 0 else 0.0
                print(f"[rl_walk] t={time.monotonic()-t_start:5.1f}s  {hz:4.1f}Hz  "
                      f"contact L{int(contact[0])}R{int(contact[1])}  "
                      f"gyro=({gyro[0]:+.2f},{gyro[1]:+.2f},{gyro[2]:+.2f})"
                      + (f"  예산초과 {over_budget_count}/50 (최대 +{over_budget_worst:.3f}s)"
                         if over_budget_count else "")
                      # UDP 명령을 쓰는 중이면 **받고 있는지**를 같이 보여준다.
                      # 이게 없으면 로봇이 안 움직일 때 패킷이 안 오는 건지
                      # 명령이 0 인 건지 화면만 봐서는 구별할 수 없다.
                      + (f"  | cmd=({command[0]:+.3f},{command[1]:+.3f},{command[2]:+.3f})"
                         f" {'STALE' if cmd_rx.stale else 'LIVE '} {cmd_rx.stats()}"
                         if cmd_rx is not None else ""),
                      flush=True)
                over_budget_count = 0
                over_budget_worst = 0.0
                t_window0 = time.monotonic()
            time.sleep(max(0.0, DT - took))

        print(f"\n[rl_walk] 종료 — {step} 스텝 / {time.monotonic()-t_start:.2f}s")
        if sess_back is not None:
            print(f"[rl_walk] 전진/후진 정책 전환 {back_switches}회")
    finally:
        _hold["stop"] = True
        # 버스 통계. 예외로 빠져나온 경우에도 찍어야 한다 — 죽은 이유가
        # 통신인지 아닌지가 여기서 갈린다. 0 이 아니면 추세를 볼 것:
        # 전압이 정상인데도 타임아웃이 늘면 배선/커넥터 쪽이다.
        try:
            if hwi.read_timeouts or hwi.read_corrupt:
                print(f"[rl_walk] 버스: 타임아웃 {hwi.read_timeouts}회"
                      f"(재시도로 살림 {hwi.read_timeout_recovered}) · "
                      f"손상응답 {hwi.read_corrupt}회 / {step} 스텝")
            else:
                print(f"[rl_walk] 버스: 통신 오류 없음 ({step} 스텝)")
        except (NameError, AttributeError):
            pass
        if "log_f" in locals() and not log_f.closed:
            log_f.close()
            print(f"[rl_walk] 스텝 로그 저장: {LOG_PATH}")
        if arm_attempted:
            try:
                hwi.hold_here()
                print("[rl_walk] 현재 위치 홀드. 토크는 켜둔 채로 둔다 — "
                      "풀려면 python3 ~/home_position.py --release")
            except Exception as e:
                print(f"[rl_walk] 종료 중 홀드 실패: {e}")
        feet.stop()
        if cmd_rx is not None:
            cmd_rx.close()
        if run_log is not None:
            run_log.record("event", event="hold_on_exit" if arm_attempted else "preflight_exit",
                           arm_attempted=arm_attempted, steps=step if "step" in locals() else 0)
            run_log.close()


if __name__ == "__main__":
    main()
