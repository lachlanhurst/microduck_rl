#!/usr/bin/env python3
"""The robot's command sweep in simulation (dukki scripts/policy/cmd_sweep.py's segments), 28/11/2026.

Every segment runs at once, ``--per`` robots each, on a flat floor with the robot's settings (robotd's filters,
legs ``LEGS_ALPHA`` default 0.84, head 0.5, and robotd's command smoothing, cmd_alpha 0.2 per tick): standing
3 s, the command as a step, held ``--hold`` s, then zero for ``--gap`` s. Measures each robot's true body
velocity (forward, sideways, turn about the vertical); the per-segment metrics are cmd_sweep_summary.py's
(segment_metrics) on the mean over the robots that did not fall, plus the spread of the steady value between
robots and the share of robots that responded (steady at least a quarter of the command, its way).

    DUKKI_KP=1 DUKKI_KD=0.07 DUKKI_CALIBRATION_SPREAD=0 DUKKI_FRICTION=0.8,1.1 \\
        uv run python scripts/dukki_cmd_sweep.py --checkpoint CKPT --sweep-dir ../runs/cmd_sweep --json out.json

``--sweep-dir`` holds copies of cmd_sweep.py and cmd_sweep_summary.py.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402
import torch  # noqa: E402

import dukki_eval as de  # noqa: E402
import dukki_fast_probe as fp  # noqa: E402,F401  (its env cfg hook: robotd's action filters)

STAND_S = 3.0
CMD_ALPHA = 0.2


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--sweep-dir", required=True)
    ap.add_argument("--sets", default="all")
    ap.add_argument("--per", type=int, default=24)
    ap.add_argument("--hold", type=float, default=5.0)
    ap.add_argument("--gap", type=float, default=3.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--json", required=True)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    sys.path.insert(0, os.path.abspath(args.sweep_dir))
    import cmd_sweep
    import cmd_sweep_summary as cs

    plan = cmd_sweep.pick(args.sets.split(","))
    de.SCENARIOS = {f"{s}{i}": c for s, i, c in plan}
    total = STAND_S + args.hold + args.gap
    torch.manual_seed(args.seed)
    env, wrapped, runner, cmd = de.build(os.environ.get("TASK", "Mjlab-Velocity-Flat-Backlash-Dukki"), args.per, total + 1.0,
                                         device=args.device)
    if args.checkpoint.endswith(".onnx"):
        policy = de.OnnxPolicy(args.checkpoint)
    else:
        runner.load(args.checkpoint, map_location=env.device)
        policy = runner.get_inference_policy(device=env.device)
    wrapped.reset()
    env.reset(seed=args.seed)
    robot = env.scene["robot"]
    mm = env.sim.mj_model
    head_body = mm.body(mm.jnt_bodyid[mm.joint("robot/head_roll").id]).name.split("/")[-1]
    hb = list(robot.body_names).index(head_body)
    n = env.num_envs
    gid = torch.arange(n, device=env.device) // args.per
    dt = env.step_dt
    steps = int(round(total / dt))
    fell = torch.zeros(n, dtype=torch.bool, device=env.device)
    ema = torch.zeros_like(cmd)
    log = {a: [] for a in ("vx", "vy", "wz")}
    trunk, head = [], []
    obs = wrapped.get_observations()
    with torch.no_grad():
        for k in range(steps):
            t = k * dt
            target = cmd if STAND_S <= t < STAND_S + args.hold else torch.zeros_like(cmd)
            ema += CMD_ALPHA * (target - ema)
            de.pin_commands(env, ema)
            action = policy(obs)
            obs, _, dones, extras = wrapped.step(action)
            timeouts = extras.get("time_outs", torch.zeros_like(dones))
            fell |= dones.bool() & ~timeouts.bool()
            log["vx"].append(robot.data.root_link_lin_vel_b[:, 0].clone())
            log["vy"].append(robot.data.root_link_lin_vel_b[:, 1].clone())
            log["wz"].append(robot.data.root_link_ang_vel_w[:, 2].clone())
            trunk.append(robot.data.root_link_ang_vel_b[:, :2].clone())
            head.append(robot.data.body_link_ang_vel_w[:, hb].clone())
    t = (np.arange(steps) + 1) * dt          # each sample is the state after its step
    sig = {a: torch.stack(v).cpu().numpy() for a, v in log.items()}   # (T, n)
    trunk = torch.stack(trunk).cpu().numpy()
    head = torch.stack(head).cpu().numpy()
    fell = fell.cpu().numpy()
    gid = gid.cpu().numpy()
    w = (t >= STAND_S + cs.STEADY_FROM) & (t < STAND_S + args.hold)
    segs = []
    for i, (s, idx, c) in enumerate(plan):
        sel = (gid == i) & ~fell
        row = {"set": s, "index": idx, "cmd": list(c), "n": int((gid == i).sum()), "falls": int(((gid == i) & fell).sum())}
        if not sel.any():
            segs.append(row)
            continue
        for k, a in enumerate(cs.AXES):
            row[a] = cs.segment_metrics(t, sig[a][:, sel].mean(1), STAND_S, STAND_S + args.hold, c[k], dt, total)
        ma = cs.main_axis(c)
        k = cs.AXES.index(ma)
        per_env = sig[ma][w][:, sel].mean(0)
        row["spread"] = float(per_env.std())
        row["responded"] = float(np.mean(per_env * np.sign(c[k]) >= 0.25 * abs(c[k]))) if c[k] else None
        row["trunk_rms"] = np.degrees(np.sqrt(np.mean(trunk[w][:, sel] ** 2, axis=(0, 1)))).tolist()
        hr = head[w][:, sel]
        row["head_rms"] = np.degrees(np.sqrt(np.mean(hr ** 2, axis=(0, 1)))).tolist()
        row["series"] = {a: sig[a][:, sel].mean(1)[::2].round(4).tolist() for a in cs.AXES}
        segs.append(row)
    res = {"checkpoint": args.checkpoint, "env": {k: v for k, v in os.environ.items() if k.startswith(("DUKKI_", "LEGS_", "HEAD_", "TASK"))},
           "stand": STAND_S, "hold": args.hold, "gap": args.gap, "dt": dt, "series_dt": 2 * dt, "head_body": head_body, "segments": segs}
    with open(args.json, "w") as fh:
        json.dump(res, fh)
    cs.show(res, f"{args.checkpoint}, friction {os.environ.get('DUKKI_FRICTION', 'task default')}")
    env.close()


if __name__ == "__main__":
    main()
