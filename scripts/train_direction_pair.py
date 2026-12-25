"""Jointly roll out two independent PPO policies in one Isaac scene."""
from __future__ import annotations

import argparse
from datetime import datetime
import json
import math
from pathlib import Path
from statistics import mean, pstdev
import time

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--forward", type=Path, required=True)
parser.add_argument("--backward", type=Path, required=True)
parser.add_argument("--result", type=Path, required=True)
parser.add_argument("--num-envs", type=int, default=4096)
parser.add_argument("--iterations", type=int, default=400)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--friction", type=float, nargs=2, default=(0.10, 0.30),
                    metavar=("MIN", "MAX"), help="Range for static and dynamic friction randomization")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
if args.num_envs < 2 or args.num_envs % 2 or args.iterations < 1:
    parser.error("num-envs must be even and iterations must be positive")
friction_min, friction_max = args.friction
if not all(map(math.isfinite, args.friction)) or not 0 <= friction_min <= friction_max:
    parser.error("--friction requires finite values and 0 <= MIN <= MAX")
for checkpoint in (args.forward, args.backward):
    if not checkpoint.is_file():
        parser.error(f"Missing checkpoint: {checkpoint}")

app = AppLauncher(args).app

import torch
from isaaclab.envs.mdp import randomize_rigid_body_com
from isaaclab.utils.io import dump_yaml
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
from open_duck_mini_isaaclab.agents.rsl_rl_compat import build_runner, load_checkpoint
from open_duck_mini_isaaclab.tasks.task_registry import env_cfg_for, runner_cfg_for
from open_duck_mini_isaaclab.tasks.velocity.joystick_env import JoystickEnv

FORWARD = "Isaac-OpenDuckMini-Joystick-V92-v0"
BACKWARD = "Isaac-OpenDuckMini-Joystick-V90-v0"
HALF = args.num_envs // 2
DIRECTIONS = ("forward", "backward", "left", "right", "turn_left", "turn_right")


def apply_pair_com(env, env_ids, asset_cfg, forward_range, backward_range):
    if env_ids is None:
        env_ids = torch.arange(env.num_envs)
    randomize_rigid_body_com(env, env_ids[env_ids < HALF], forward_range, asset_cfg)
    randomize_rigid_body_com(env, env_ids[env_ids >= HALF], backward_range, asset_cfg)


class DirectionPairEnv(JoystickEnv):
    def _sample_command(self, env_ids):
        commands = super()._sample_command(env_ids)
        vx = commands[:, 0].abs()
        commands[:, 0] = torch.where(env_ids < HALF, vx, -vx)
        return commands


class RolloutBatch:
    """Expose just one policy's observations and storage size to PPO."""

    def __init__(self, env, rows):
        self.env = env
        self.rows = rows
        self.cfg = env.cfg
        self.device = env.device
        self.num_actions = env.num_actions
        self.num_envs = HALF

    def get_observations(self):
        return self.env.get_observations()[self.rows]


class DirectionMetrics:
    def __init__(self, device):
        self.total = torch.zeros((6, 3), device=device)

    def record(self, command, velocity, terminated):
        active = command.abs() > 0.005
        pure = active.sum(dim=1) == 1
        for index, (axis, sign) in enumerate(((0, 1), (0, -1), (1, 1), (1, -1), (2, 1), (2, -1))):
            mask = pure & (sign * command[:, axis] > 0.005)
            successful = mask & ~terminated
            error = (velocity[:, axis] - command[:, axis]).abs()
            self.total[index, 0] += mask.sum()
            self.total[index, 1] += (mask & terminated).sum()
            self.total[index, 2] += torch.where(successful, error, 0).sum()

    def publish(self, writer, step):
        for direction, (samples, falls, error) in zip(DIRECTIONS, self.total.tolist()):
            if samples:
                writer.add_scalar(f"direction/{direction}/resets_per_1000", 1000 * falls / samples, step)
            if samples > falls:
                writer.add_scalar(f"direction/{direction}/velocity_mae", error / (samples - falls), step)
        self.total.zero_()


def plateau(history):
    if len(history) < 150:
        return False
    tail = history[-90:]
    centers = [mean(tail[index:index + 30]) for index in range(0, 90, 30)]
    scale = max(abs(mean(tail)), 1.0)
    return max(centers) - min(centers) <= .01 * scale and pstdev(tail) <= .06 * scale


def train():
    cfg = env_cfg_for(FORWARD)
    back_cfg = env_cfg_for(BACKWARD)
    cfg.scene.num_envs = args.num_envs
    cfg.seed = args.seed
    cfg.lin_vel_x_range = (0.0, cfg.lin_vel_x_range[1])
    cfg.pure_axis_prob = 0.6
    cfg.pure_axis_weights = (1.0, 1.0, 1.0)
    material = cfg.events.physics_material.params
    material["static_friction_range"] = material["dynamic_friction_range"] = tuple(args.friction)
    com = cfg.events.com_back
    com.func = apply_pair_com
    com.params = dict(asset_cfg=com.params["asset_cfg"], forward_range=com.params["com_range"],
                      backward_range=back_cfg.events.com_back.params["com_range"])
    agent_cfgs = [runner_cfg_for(task) for task in (FORWARD, BACKWARD)]
    env = RslRlVecEnvWrapper(DirectionPairEnv(cfg), clip_actions=agent_cfgs[0].clip_actions)
    u = env.unwrapped
    root = Path("logs/rsl_rl/open_duck_mini_v2_joystick").resolve()
    tag = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    partitions = (slice(0, HALF), slice(HALF, None))
    runners, folders, starts = [], [], []
    try:
        for role, agent, rows, source in zip(
            ("forward_v92", "backward_v90"), agent_cfgs, partitions, (args.forward, args.backward)
        ):
            folder = root / f"{tag}_friction_pair_{role}"
            agent.seed = args.seed
            runner = build_runner(RolloutBatch(env, rows), agent, log_dir=str(folder))
            load_checkpoint(runner, str(source), load_optimizer=True)
            runner.alg.train_mode()
            runner.logger.init_logging_writer()
            dump_yaml(str(folder / "params/env.yaml"), cfg)
            dump_yaml(str(folder / "params/agent.yaml"), agent)
            starts.append(runner.current_learning_iteration)
            runners.append(runner)
            folders.append(folder)

        u.episode_length_buf = torch.randint_like(u.episode_length_buf, high=int(u.max_episode_length))
        obs = env.get_observations()
        histories = [[], []]
        direction = DirectionMetrics(env.device)
        steps_per_env = runners[0].cfg["num_steps_per_env"]
        assert runners[1].cfg["num_steps_per_env"] == steps_per_env
        print(f"[pair] {HALF} envs per policy, friction {friction_min:.2f}–{friction_max:.2f}, "
              "six directional commands", flush=True)
        reason = "budget_reached"
        for count in range(1, args.iterations + 1):
            start = time.monotonic()
            with torch.inference_mode():
                for _ in range(steps_per_env):
                    actions = torch.cat([r.alg.act(obs[s]) for r, s in zip(runners, partitions)])
                    command = u._command[:, :3].clone()
                    obs, reward, done, extras = env.step(actions)
                    for r, s in zip(runners, partitions):
                        timeouts = {"time_outs": extras["time_outs"][s]} if "time_outs" in extras else {}
                        r.alg.process_env_step(obs[s], reward[s], done[s], timeouts)
                        r.logger.process_env_step(reward[s], done[s], {})
                    velocity = torch.cat((u._robot.data.root_lin_vel_b[:, :2],
                                          u._robot.data.root_ang_vel_b[:, 2:3]), dim=1)
                    direction.record(command, velocity, u.reset_terminated)
                for r, s in zip(runners, partitions):
                    r.alg.compute_returns(obs[s])
            rollout_time = time.monotonic() - start

            for r, initial, history in zip(runners, starts, histories):
                update_start = time.monotonic()
                losses = r.alg.update()
                step = initial + count - 1
                r.current_learning_iteration = step
                r.logger.log(it=step, start_it=initial, total_it=initial + args.iterations,
                             collect_time=rollout_time, learn_time=time.monotonic() - update_start,
                             loss_dict=losses, learning_rate=r.alg.learning_rate,
                             action_std=r.alg.get_policy().output_std, rnd_weight=None)
                if r.logger.rewbuffer:
                    history.append(mean(r.logger.rewbuffer))
            direction.publish(runners[0].logger.writer, count)
            rewards = [round(h[-1], 2) if h else None for h in histories]
            print(f"[pair] {count}/{args.iterations} rewards {rewards}", flush=True)

            converged = count % 10 == 0 and all(plateau(h) for h in histories)
            if count % 100 == 0 or converged or count == args.iterations:
                checkpoints = []
                for r, folder in zip(runners, folders):
                    saved = folder / f"model_{r.current_learning_iteration}.pt"
                    r.save(str(saved))
                    checkpoints.append(str(saved))
            if converged:
                reason = "both_rewards_stable"
                break

        result = dict(forward=checkpoints[0], backward=checkpoints[1], iterations=count,
                      reason=reason, friction=list(args.friction), seed=args.seed, envs_per_policy=HALF,
                      recent_reward=[mean(history[-30:]) if history else None for history in histories])
        args.result.parent.mkdir(parents=True, exist_ok=True)
        tmp = args.result.with_suffix(".tmp")
        tmp.write_text(json.dumps(result, indent=2) + "\n")
        tmp.replace(args.result)
        print(json.dumps(result), flush=True)
    finally:
        for r in runners:
            r.logger.stop_logging_writer()
        env.close()


try:
    train()
finally:
    app.close()
