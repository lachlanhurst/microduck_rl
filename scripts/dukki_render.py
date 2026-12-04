#!/usr/bin/env python3
"""Render a video of a Dukki walking checkpoint on CPU.

One robot, a scripted sequence of commands, a camera that follows the trunk,
and an overlay with the command, the measured velocity and the most loaded
joints' motor torque (the J288 clamps at 1.0 N.m). Training domain
randomization is kept, pushes are off.

    uv run scripts/dukki_render.py --task Mjlab-Velocity-Flat-Dukki \\
        --checkpoint path/model_2999.pt --out dukki.mp4

--sequence takes name:vx:vy:yaw:seconds segments, e.g.
    stand:0:0:0:4 walk:0.2:0:0:5 turn:0:0:1.0:5
"""

from __future__ import annotations

import argparse
from dataclasses import asdict

import imageio.v2 as imageio
import mujoco
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

import mjlab_microduck.tasks  # noqa: F401  (registers tasks)
from mjlab_microduck.tasks.dukki import check_cfg_matches_run
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
from rsl_rl.runners import OnPolicyRunner

DEFAULT_SEQUENCE = ["stand:0:0:0:4", "walk:0.2:0:0:5", "turn:0:0:1.0:5"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", default="Mjlab-Velocity-Flat-Dukki")
    ap.add_argument("--checkpoint", required=True, help="model_N.pt, or an exported .onnx policy")
    ap.add_argument("--out", default="dukki.mp4")
    ap.add_argument("--sequence", nargs="+", default=DEFAULT_SEQUENCE)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--distance", type=float, default=0.75, help="camera distance [m]")
    ap.add_argument("--azimuth", type=float, default=135.0, help="[deg], relative to the trunk heading")
    ap.add_argument("--elevation", type=float, default=-18.0)
    ap.add_argument("--label", default="", help="title line in the overlay")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--csv", help="also write every step here: time, segment, height, speeds, motor torques")
    ap.add_argument(
        "--start",
        choices=("task", "sitting", "standing", "face_down", "face_up"),
        default="task",
        help="starting posture where the task mixes them (sit-stand, stand-up): its own random mix, or forced",
    )
    ap.add_argument("--terrain", help="TYPE:ROW on a terrain task, e.g. stairs:4 (rows 0..4 of rising difficulty)")
    ap.add_argument("--start-x", type=float, default=0.0, help="start this far [m] from the tile centre along x (with --yaw)")
    ap.add_argument("--yaw", type=float, help="starting heading [deg], at the tile's centre (default: the task's random reset)")
    ap.add_argument("--fixed-camera", action="store_true",
                    help="keep the camera's azimuth at the starting heading (default: turn with the trunk, which hides a twist)")
    ap.add_argument("--robot-filters", action="store_true", help="robotd's target low-pass: legs 0.7, head 0.5")
    args = ap.parse_args()

    segments = []
    for item in args.sequence:
        name, vx, vy, yaw, secs = item.split(":")
        segments.append((name, float(vx), float(vy), float(yaw), float(secs)))
    total = sum(s[4] for s in segments)

    cfg = load_env_cfg(args.task)
    cfg.scene.num_envs = 1
    cfg.episode_length_s = total + 10.0
    ground = cfg.events.get("set_ground_state")
    if args.start != "task":
        if ground is None:
            raise SystemExit(f"--start {args.start}: {args.task} has no set_ground_state reset to force")
        for key in ("face_down", "face_up", "sitting", "standing"):
            ground.params[f"{key}_prob"] = 1.0 if args.start == key else 0.0
        # A curriculum that rewrites the mix (stand-up) would undo the forced start.
        for name in [k for k, t in cfg.curriculum.items() if (t.params or {}).get("event_name") == "set_ground_state"]:
            del cfg.curriculum[name]
    removed = [k for k in cfg.events if "push" in k or "topple" in k]
    for name in removed:
        del cfg.events[name]
    # Curricula that adjust a removed event by name (sit-stand, stand-up) would fail on start.
    for name in [k for k, t in cfg.curriculum.items() if (t.params or {}).get("event_name") in removed]:
        del cfg.curriculum[name]
    for term in cfg.commands.values():
        term.resampling_time_range = (1e6, 1e6)
    tile = None
    if args.terrain:
        gen = cfg.scene.terrain.terrain_generator
        if gen is None:
            raise SystemExit(f"--terrain: {args.task} has no terrain generator")
        kind, row = args.terrain.split(":")
        gen.curriculum, gen.num_rows, gen.seed = True, 5, 0
        cfg.curriculum.pop("terrain_levels", None)
        tile = (int(row), list(gen.sub_terrains).index(kind))
    if args.yaw is not None:
        pose = cfg.events["reset_base"].params["pose_range"]
        pose.update(x=(args.start_x, args.start_x), y=(0.0, 0.0), yaw=(float(np.radians(args.yaw)),) * 2)
    if args.robot_filters:
        from dataclasses import fields

        from mjlab_microduck.tasks.lowpass_action import LowPassJointPositionActionCfg

        a = cfg.actions["joint_pos"]
        kept = {f.name: getattr(a, f.name) for f in fields(a) if f.init and f.name != "lowpass"}
        cfg.actions["joint_pos"] = LowPassJointPositionActionCfg(
            **kept, lowpass={r".*(hip|knee|ankle).*": 0.7, r"(neck|head)_.*": 0.5}
        )
    check_cfg_matches_run(cfg, args.checkpoint)
    # Seed before the env exists: its startup randomisation (masses, CoM, encoder offsets) draws then,
    # so two checkpoints rendered with one seed meet the same robot.
    cfg.seed = args.seed
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    env = ManagerBasedRlEnv(cfg=cfg, device="cpu")
    if tile is not None:
        terrain = env.scene.terrain
        terrain.terrain_levels[:] = tile[0]
        terrain.terrain_types[:] = tile[1]
        terrain.env_origins[:] = terrain.terrain_origins[tile[0], tile[1]]
    rl_cfg = load_rl_cfg(args.task)
    wrapped = RslRlVecEnvWrapper(env, clip_actions=rl_cfg.clip_actions)
    if args.checkpoint.endswith(".onnx"):
        # An exported policy (61-D obs in, 14 actions out), e.g. one of Pollen's: one env, so
        # the batch-1 graph runs as is.
        import onnxruntime as ort

        session = ort.InferenceSession(args.checkpoint)
        input_name = session.get_inputs()[0].name

        def policy(obs):
            x = obs["actor"].numpy().astype("float32")
            return torch.as_tensor(session.run(None, {input_name: x})[0])
    else:
        runner = (load_runner_cls(args.task) or OnPolicyRunner)(wrapped, asdict(rl_cfg), device="cpu")
        runner.load(args.checkpoint, map_location="cpu")
        policy = runner.get_inference_policy(device="cpu")

    env.reset(seed=args.seed)
    robot = env.scene["robot"]
    act = robot.actuators[0]
    names = [n.replace("left_", "L ").replace("right_", "R ") for n in act.target_names]
    twist = env.command_manager.get_term("twist")

    def pin(vx, vy, yaw):
        for flag in ("is_standing_env", "is_heading_env", "is_world_env"):
            if hasattr(twist, flag):
                getattr(twist, flag)[:] = False
        twist.vel_command_b[:] = torch.tensor([vx, vy, yaw])
        for name in ("head_pose", "body_pose"):
            if name in env.command_manager.active_terms:
                env.command_manager.get_term(name)._command[:] = 0.0

    mj_model = env.sim.mj_model
    mj_data = mujoco.MjData(mj_model)
    renderer = mujoco.Renderer(mj_model, args.height, args.width)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.distance, cam.elevation = args.distance, args.elevation
    trunk = robot.indexing.body_ids[0]  # root body
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Menlo.ttc", 22)
    except OSError:
        font = ImageFont.load_default()

    fps = int(round(1.0 / env.step_dt))
    writer = imageio.get_writer(args.out, fps=fps, codec="libx264", quality=8, macro_block_size=8)
    obs = wrapped.get_observations()
    look = None
    log = open(args.csv, "w") if args.csv else None
    if log:
        log.write("t,segment,vx_cmd,height,tilt_deg,vx,vy,yaw_rate," + ",".join(f"tau_{n.replace(' ', '_')}" for n in names) + "\n")
    t = 0.0
    heading0 = None
    with torch.no_grad():
        for name, vx, vy, yaw, secs in segments:
            for _ in range(int(round(secs / env.step_dt))):
                pin(vx, vy, yaw)
                obs, *_ = wrapped.step(policy(obs))

                mj_data.qpos[:] = env.sim.data.qpos[0].cpu().numpy()
                mj_data.qvel[:] = env.sim.data.qvel[0].cpu().numpy()
                mujoco.mj_forward(mj_model, mj_data)
                pos = mj_data.xpos[trunk].copy()
                look = pos if look is None else 0.9 * look + 0.1 * pos  # smooth the follow
                heading = np.degrees(robot.data.heading_w[0].item())
                if args.fixed_camera:
                    heading0 = heading if heading0 is None else heading0
                    heading = heading0
                cam.lookat[:] = [look[0], look[1], look[2] - 0.03]
                cam.azimuth = heading + args.azimuth
                renderer.update_scene(mj_data, camera=cam)
                frame = Image.fromarray(renderer.render())

                v = robot.data.root_link_lin_vel_b[0, :2].numpy()
                w = robot.data.root_link_ang_vel_b[0, 2].item()
                if hasattr(act, "reported_torque"):
                    tau = act.reported_torque[0].abs().numpy()
                else:  # e.g. the XL330: the joint torque the actuator applies
                    tau = env.sim.data.qfrc_actuator[0, act._dof_ids].abs().cpu().numpy()
                top = np.argsort(-tau)[:3]
                t += env.step_dt
                if log:
                    log.write(
                        # Tilt: the trunk's z axis from vertical. A body propped on its head
                        # can reach standing height while pitched well over.
                        f"{t:.3f},{name},{vx:g},{mj_data.xpos[trunk][2]:.4f},"
                        f"{np.degrees(np.arccos(np.clip(mj_data.xmat[trunk][8], -1, 1))):.1f},"
                        f"{v[0]:.3f},{v[1]:.3f},{w:.3f},"
                        + ",".join(f"{x:.3f}" for x in tau)
                        + "\n"
                    )
                lines = [
                    args.label,
                    f"{name:6s} command vx {vx:+.2f} vy {vy:+.2f} m/s  yaw {yaw:+.2f} rad/s",
                    f"       measured vx {v[0]:+.2f} vy {v[1]:+.2f} m/s  yaw {w:+.2f} rad/s",
                    "motor torque (clamp 1.00 N.m): "
                    + "  ".join(f"{names[i]} {tau[i]:.2f}" for i in top),
                ]
                draw = ImageDraw.Draw(frame)
                draw.rectangle([0, 0, args.width, 26 * len(lines) + 14], fill=(0, 0, 0))
                for i, line in enumerate(lines):
                    colour = (255, 120, 90) if i == 3 and tau[top[0]] > 0.95 else (235, 235, 235)
                    draw.text((12, 8 + 26 * i), line, fill=colour, font=font)
                writer.append_data(np.asarray(frame))
    writer.close()
    if log:
        log.close()
    env.close()
    print(f"wrote {args.out} ({total:.0f} s at {fps} fps)")


if __name__ == "__main__":
    main()
