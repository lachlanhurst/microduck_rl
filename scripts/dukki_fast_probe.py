#!/usr/bin/env python3
"""What limits a Dukki walk checkpoint's top speed: the policy's choice or the servos? (26/11/2026)

One group of robots per forward command (``--speeds``), on a flat floor with the robot's settings (robotd's
filters, legs ``LEGS_ALPHA`` default 0.84, head 0.5): 2 s standing, a 1 s ramp to the command, then
``--seconds`` at it, measured after the first second of it. Per group:

- speed reached (body forward velocity, mean; the straight-line speed over the window; the speed along the
  heading at the window's start, and how far the heading turned) and falls;
- gait: steps per second (touchdowns of both feet), step length (speed / step rate), the share of time with
  both feet down, each foot's mean air time;
- servos: per joint, the 95th percentile of joint speed, the share of time above the 18.6 rad/s of the J288
  identification, and the share of time the motor torque is at a limit: the firmware clamp or the supply
  voltage's back-EMF limit at that speed (``|tau| >= 0.95`` of either, the J288 BAM model's own law);
- the trunk's roll, pitch and yaw rate RMS and the policy's action change per tick;
- every reward term's mean per second (unweighted by dt), so a term that pays less as speed rises shows.

    DUKKI_KP=1 DUKKI_KD=0.07 DUKKI_CALIBRATION_SPREAD=0 DUKKI_FRICTION=1,1.5 \\
        uv run python scripts/dukki_fast_probe.py --checkpoint CKPT [--speeds 0.3,0.4,0.5,0.6,0.7] [--json out]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import fields

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402
import torch  # noqa: E402

import dukki_eval as de  # noqa: E402

STAND_S, RAMP_S, SKIP_S = 2.0, 1.0, 1.0
IDENTIFIED = de.IDENTIFIED_SPEED
_load = de.load_env_cfg


def _cfg(task):
    cfg = _load(task)
    if os.environ.get("PROBE_COM_Y") is not None:  # a fixed whole-robot CoM shift instead of the per-episode trunk CoM draw
        cfg.events.pop("randomize_com", None)
        cfg.curriculum.pop("com_range", None)
    from mjlab_microduck.tasks.lowpass_action import LowPassJointPositionActionCfg

    legs = float(os.environ.get("LEGS_ALPHA", "0.84"))
    head = float(os.environ.get("HEAD_ALPHA", "0.5"))
    if legs < 1.0 or head < 1.0:
        a = cfg.actions["joint_pos"]
        kept = {f.name: getattr(a, f.name) for f in fields(a) if f.init and f.name not in ("lowpass", "lowpass_range")}
        cfg.actions["joint_pos"] = LowPassJointPositionActionCfg(
            **kept, lowpass={r".*(hip|knee|ankle).*": legs, r"(neck|head)_.*": head})
    return cfg


de.load_env_cfg = _cfg


def _model(act):
    bam = act._bam_model
    inner = getattr(bam, "actuator", None)
    return getattr(inner, "model", None) or bam.model


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--speeds", default="0.3,0.4,0.5,0.6,0.7")
    ap.add_argument("--per", type=int, default=32)
    ap.add_argument("--seconds", type=float, default=8.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--hold", help="kp,cap: a heading hold as robotd would add it. The heading is the integrated vertical "
                    "turn rate; from the start of the ramp the turn command gets kp * (target - heading), at most +-cap rad/s, "
                    "the target turning at the commanded rate")
    ap.add_argument("--yaws", default="0", help="turn commands [rad/s] combined with every speed, e.g. 0,0.5,-0.5")
    ap.add_argument("--sides", default="0", help="sideways commands [m/s] combined with every speed and turn, e.g. 0.2,-0.2")
    ap.add_argument("--gyro-bias", type=float, default=0.0, help="rad/s added to the turn rate the hold integrates")
    ap.add_argument("--imu-roll", type=float, default=0.0, help="deg: the IMU mounted rolled about the trunk's x (env._imu_misalign_quat)")
    ap.add_argument("--com-y", type=float, help="mm: move the whole robot's centre of mass along the trunk's y (+ = left) by "
                    "moving the trunk body's; replaces training's per-episode trunk CoM draw")
    ap.add_argument("--sole-pitch", help="left,right deg: tilt each sole about the robot's lateral axis through its centre "
                    "(+ = toe down), a sole thicker at one end than the other")
    ap.add_argument("--bias", help="joint=deg[,joint=deg]: a fixed encoder offset (reading = true + offset, targets in the reading "
                    "frame, as a wrong zero on the robot); every other joint's offset is set to 0")
    ap.add_argument("--friction", help="regex=scale[,regex=scale]: fixed per-joint friction scales on BAM's fit, every joint "
                    "1.0 unless a pattern matches it (last match wins), in place of training's per-episode draw")
    ap.add_argument("--json")
    ap.add_argument("--cmds", help="vx:vy:wz[,vx:vy:wz]: exactly these commands, one group each, in place of "
                    "--speeds x --sides x --yaws (write --cmds=... when the first is negative)")
    ap.add_argument("--track", help="write every leg joint's reading, target and motor torque per tick, from the end of "
                    "the ramp, to this .npz: what robotd's state stream holds on the robot (30/11/2026, for the joint "
                    "friction comparison, dukki scratch/friction_load/)")
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    if args.com_y is not None:
        os.environ["PROBE_COM_Y"] = str(args.com_y)
    speeds = [float(v) for v in args.speeds.split(",")]
    yaws = [float(v) for v in args.yaws.split(",")]
    sides = [float(v) for v in args.sides.split(",")]
    de.SCENARIOS = {(f"fwd{v:.2f}" + (f" side{s:+.2f}" if s else "") + (f" yaw{w:+.1f}" if w else "")): (v, s, w)
                    for v in speeds for s in sides for w in yaws}
    if args.cmds:
        de.SCENARIOS = {f"cmd {c}": tuple(float(x) for x in c.split(":")) for c in args.cmds.split(",")}
    total = STAND_S + RAMP_S + args.seconds
    torch.manual_seed(args.seed)
    env, wrapped, runner, cmd = de.build(os.environ.get("TASK", "Mjlab-Velocity-Flat-Backlash-Dukki"), args.per, total,
                                         device=args.device)
    if args.checkpoint.endswith(".onnx"):
        policy = de.OnnxPolicy(args.checkpoint)
    else:
        runner.load(args.checkpoint, map_location=env.device)
        policy = runner.get_inference_policy(device=env.device)
    wrapped.reset()
    env.reset(seed=args.seed)
    robot = env.scene["robot"]
    if args.imu_roll:
        import math
        q = torch.zeros(env.num_envs, 4, device=env.device)
        q[:, 0] = math.cos(math.radians(args.imu_roll) / 2)
        q[:, 1] = math.sin(math.radians(args.imu_roll) / 2)
        env._imu_misalign_quat = q
    grav_obs = []
    if args.sole_pitch:
        import math
        mm = env.sim.mj_model
        for side, deg in zip(("left", "right"), (float(v) for v in args.sole_pitch.split(","))):
            gid = mm.geom(f"robot/{side}_foot_collision").id
            bid = mm.geom_bodyid[gid]
            Rb = env.sim.data.xmat[0, bid].reshape(3, 3).cpu().double().numpy()
            ax = Rb.T @ np.array([0.0, 1.0, 0.0])   # the world's lateral axis in the foot body's frame, standing
            ax /= np.linalg.norm(ax)
            h = math.radians(deg) / 2               # + toe down: a rotation about +y tips +x (forward) down
            qa = torch.tensor([math.cos(h), *(math.sin(h) * ax)], dtype=env.sim.model.geom_quat.dtype, device=env.device)
            gq = env.sim.model.geom_quat
            shared = gq.dim() == 3 and gq.stride(0) == 0   # one copy broadcast over the worlds
            target = gq[0, gid] if shared else gq[..., gid, :]
            q0 = target.clone()
            w1, x1, y1, z1 = qa
            w2, x2, y2, z2 = q0[..., 0], q0[..., 1], q0[..., 2], q0[..., 3]
            target[...] = torch.stack([w1*w2-x1*x2-y1*y2-z1*z2, w1*x2+x1*w2+y1*z2-z1*y2,
                                                                 w1*y2-x1*z2+y1*w2+z1*x2, w1*z2+x1*y2-y1*x2+z1*w2], dim=-1)
            print(f"sole {side}: tilted {deg:+.1f} deg about {np.round(ax, 3)} (foot body frame; geom_quat shared {shared}); "
                  f"world 0 now {gq[0, gid].cpu().numpy().round(4)}, last world {gq[-1, gid].cpu().numpy().round(4)}")
    legs_roll = []
    if args.bias is not None:
        eb = robot.data.encoder_bias
        eb[:] = 0.0
        jn = list(robot.joint_names)
        for item in filter(None, args.bias.split(",")):
            name, deg = item.split("=")
            eb[:, jn.index(name)] = float(np.radians(float(deg)))
        if hasattr(env, "_imu_misalign_quat"):   # a clean IMU, so the standing roll is the trunk's own
            q = torch.zeros(env.num_envs, 4, device=env.device); q[:, 0] = 1.0
            env._imu_misalign_quat = q
        import mujoco
        cpu_m = env.sim.mj_model
        cpu_d = mujoco.MjData(cpu_m)
        tr_id = cpu_m.body("robot/trunk_base").id
        foot_sites = [cpu_m.site("robot/left_foot").id, cpu_m.site("robot/right_foot").id]
        jadr = [cpu_m.jnt_qposadr[cpu_m.joint("robot/" + n).id] for n in jn]
        print("encoder offsets (deg): " + ", ".join(f"{n} {np.degrees(float(eb[0, i])):+.1f}" for i, n in enumerate(jn) if float(eb[0, i]) != 0.0))
    if args.friction is not None:
        import re
        from mjlab_microduck.actuator.friction_dr_bam import FrictionDRMixin
        rules = [(re.compile(k), float(v)) for k, v in (item.split("=") for item in filter(None, args.friction.split(",")))]
        for a in robot.actuators:
            if not isinstance(a, FrictionDRMixin):
                continue
            names_a = [n.split("/")[-1] for n in a.target_names]
            scale = torch.ones(env.num_envs, len(names_a), device=env.device)
            for j, n in enumerate(names_a):
                for rx, v in rules:
                    if rx.fullmatch(n):
                        scale[:, j] = v
            a.friction_scale = scale
            print("friction scales: " + ", ".join(f"{n} {float(scale[0, j]):.2f}" for j, n in enumerate(names_a) if float(scale[0, j]) != 1.0))
    stand_err = []
    term_jp = env.action_manager.get_term("joint_pos")
    term_names = [n.split("/")[-1] for n in term_jp._target_names]
    stand_tau = []
    if args.com_y is not None:
        mm = env.sim.mj_model
        tb = mm.body("robot/trunk_base").id
        robot_mass = float(sum(mm.body_mass[i] for i in range(mm.nbody) if mm.body(i).name.startswith("robot/")))
        shift = args.com_y / 1000.0 * robot_mass / float(mm.body_mass[tb])
        env.sim.model.body_ipos[..., tb, 1] += shift
        print(f"CoM y {args.com_y:+.1f} mm: trunk body CoM moved {shift * 1000:+.1f} mm (trunk {mm.body_mass[tb]:.3f} of {robot_mass:.3f} kg)")
    act = robot.actuators[0]
    names = list(act.target_names)
    jids = act._target_ids_list
    m = _model(act)
    kt, R, ke, tlim = m.kt.value, m.R.value, m.ke.value, m.torque_limit.value
    feet = env.scene["feet_ground_contact"]
    rm = env.reward_manager
    terms = list(rm.active_terms)
    n = env.num_envs
    gid = torch.arange(n, device=env.device) // args.per
    dt = env.step_dt
    steps = int(round(total / dt))
    t_meas = STAND_S + RAMP_S + SKIP_S

    fell = torch.zeros(n, dtype=torch.bool, device=env.device)
    vy, vx, qd_log, at_limit, fast, rates, dact, rew = [], [], [], [], [], [], [], []
    touch = torch.zeros(n, 2, device=env.device)
    down = None
    both_down = torch.zeros(n, device=env.device)
    air = torch.zeros(n, 2, device=env.device)
    samples = 0
    p0 = h0 = None
    hold = [float(v) for v in args.hold.split(",")] if args.hold else None
    psi = torch.zeros(n, device=env.device)   # the hold's heading estimate
    target = None
    corr_log, cap_log = [], []
    obs = wrapped.get_observations()
    prev_action = None
    trk_q, trk_tau, trk_T = [], [], []
    if args.track:
        LEGN = [f"{sd}_{j}" for sd in ("left", "right") for j in ("hip_yaw", "hip_roll", "hip_pitch", "knee", "ankle")]
        trk_cols = [term_names.index(nm) for nm in LEGN]
        trk_ids = torch.arange(robot.data.joint_pos.shape[1], device=env.device)[term_jp._target_ids][trk_cols]
        act_cols = [[nm.split("/")[-1] for nm in names].index(nm) for nm in LEGN]
    with torch.no_grad():
        for k in range(steps):
            t = k * dt
            share = 0.0 if t < STAND_S else min(1.0, (t - STAND_S) / RAMP_S)
            c = cmd * share
            psi += (robot.data.root_link_ang_vel_w[:, 2] + args.gyro_bias) * dt
            if hold is not None and share > 0.0:
                if target is None:
                    target = psi.clone()
                target += c[:, 2] * dt
                err = torch.atan2(torch.sin(target - psi), torch.cos(target - psi))
                corr = torch.clamp(hold[0] * err, -hold[1], hold[1])
                c = c.clone()
                c[:, 2] += corr
                if t >= t_meas:
                    corr_log.append(corr.abs())
                    cap_log.append((corr.abs() >= hold[1] - 1e-6).float())
            de.pin_commands(env, c)
            action = policy(obs)
            if args.track and t >= STAND_S + RAMP_S:
                # As robotd's frame: the readings the policy is about to act on, the motor torque at that moment (under
                # the previous target), and below the target this tick produces.
                trk_q.append((robot.data.joint_pos + robot.data.encoder_bias)[:, trk_ids].cpu())
                trk_tau.append(env.sim.data.qfrc_actuator[:, act._dof_ids][:, act_cols].cpu())
            obs, _, dones, extras = wrapped.step(action)
            if args.track and t >= STAND_S + RAMP_S:
                trk_T.append(term_jp._processed_actions[:, trk_cols].cpu())
            timeouts = extras.get("time_outs", torch.zeros_like(dones))
            fell |= dones.bool() & ~timeouts.bool()
            if 1.0 <= t < STAND_S:
                grav_obs.append(obs["actor"][:, 3:6].mean(0))
                if args.bias is not None and k % 5 == 0:
                    # What imu_vs_legs.py does on the robot: the soles' down in the trunk frame by forward kinematics of the
                    # joint readings (true + offset), against the true trunk tilt.
                    reads = (robot.data.joint_pos + robot.data.encoder_bias)[:8].cpu().numpy()
                    gq = robot.data.projected_gravity_b[:8].cpu().numpy()
                    for e in range(reads.shape[0]):
                        cpu_d.qpos[:] = cpu_m.qpos0
                        for i, a in enumerate(jadr):
                            cpu_d.qpos[a] = reads[e, i]
                        mujoco.mj_kinematics(cpu_m, cpu_d)
                        Rt = cpu_d.xmat[tr_id].reshape(3, 3)
                        downs = [-(Rt.T @ cpu_d.site_xmat[sid].reshape(3, 3)[:, 2]) for sid in foot_sites]
                        lg = downs[0] + downs[1]
                        g = gq[e] / np.linalg.norm(gq[e])
                        roll = lambda v: np.degrees(np.arctan2(v[1], -v[2]))
                        legs_roll.append((roll(g), roll(lg), roll(downs[0]), roll(downs[1])))
                tq = act.reported_torque if getattr(act, "reported_torque", None) is not None else \
                    env.sim.data.qfrc_actuator[:, act._dof_ids]
                stand_tau.append(tq.abs().mean(0))
                # target minus position in the reading frame, as robotd reports it on the robot
                stand_err.append((term_jp._processed_actions - (robot.data.joint_pos + robot.data.encoder_bias)[:, term_jp._target_ids]).mean(0))
            if t < t_meas:
                prev_action = action.clone()
                down = feet.data.found[..., 0] > 0 if feet.data.found.dim() == 3 else feet.data.found > 0
                continue
            samples += 1
            if p0 is None:
                p0, h0 = robot.data.root_link_pos_w[:, :2].clone(), robot.data.heading_w.clone()
                psi0 = psi.clone()
            vx.append(robot.data.root_link_lin_vel_b[:, 0].clone())
            vy.append(robot.data.root_link_lin_vel_b[:, 1].clone())
            qd = robot.data.joint_vel[:, jids]
            qd_log.append(qd.abs().cpu())
            tau = act.reported_torque.abs() if getattr(act, "reported_torque", None) is not None else \
                env.sim.data.qfrc_actuator[:, act._dof_ids].abs()
            vin = act.vin_tensor
            g = kt / R
            v_lim = (g * (vin - ke * qd.abs())).clamp(min=0.0)  # motoring limit at this speed
            lim = torch.minimum(v_lim, torch.full_like(v_lim, tlim))
            at_limit.append((tau >= 0.95 * lim).float().cpu())
            fast.append((qd.abs() > IDENTIFIED).float().cpu())
            rates.append(robot.data.root_link_ang_vel_b.clone())
            dact.append((action - prev_action).abs().max(dim=1).values)
            prev_action = action.clone()
            rew.append(rm._step_reward.clone())
            now = feet.data.found[..., 0] > 0 if feet.data.found.dim() == 3 else feet.data.found > 0
            touch += (now & ~down).float()
            both_down += (now[:, 0] & now[:, 1]).float()
            air += (~now).float()
            down = now
    window = samples * dt
    disp = robot.data.root_link_pos_w[:, :2] - p0
    net = torch.linalg.norm(disp, dim=1) / window  # straight-line speed over the window
    along = (disp[:, 0] * torch.cos(h0) + disp[:, 1] * torch.sin(h0)) / window  # along the starting heading
    dh = robot.data.heading_w - h0
    turned = torch.atan2(torch.sin(dh), torch.cos(dh)).abs()
    yaw_rate = (psi - psi0 - args.gyro_bias * window) / window  # mean turn rate over the window, unwrapped
    corr_mean = torch.stack(corr_log).mean(0) if corr_log else None
    cap_share = torch.stack(cap_log).mean(0) if cap_log else None
    vx = torch.stack(vx).mean(0)
    vy = torch.stack(vy).mean(0)
    qd_all = torch.cat([q.unsqueeze(0) for q in qd_log])     # (T, n, J)
    lim_all = torch.cat([q.unsqueeze(0) for q in at_limit])
    fast_all = torch.cat([q.unsqueeze(0) for q in fast])
    rates = torch.stack(rates)                               # (T, n, 3)
    dact = torch.stack(dact)
    rew = torch.stack(rew)                                   # (T, n, terms)
    out = {}
    if args.track:
        np.savez_compressed(
            args.track, q=torch.stack(trk_q).numpy(), target=torch.stack(trk_T).numpy(), tau=torch.stack(trk_tau).numpy(),
            gid=gid.cpu().numpy(), fell=fell.cpu().numpy(), labels=np.array(list(de.SCENARIOS)),
            cmds=np.array(list(de.SCENARIOS.values()), dtype=float), dt=dt, names=np.array(LEGN), skip_s=SKIP_S,
            vx=vx.cpu().numpy(), vy=vy.cpu().numpy(), yaw_rate=yaw_rate.cpu().numpy(),
            steps_per_s=(touch.sum(1) / window).cpu().numpy(), friction=str(args.friction),
            kp=float(os.environ.get("DUKKI_KP", "nan")), kd=float(os.environ.get("DUKKI_KD", "nan")))
    print(f"IMU roll {args.imu_roll:+.1f} deg: gravity seen standing {torch.stack(grav_obs).mean(0).cpu().numpy().round(4)}")
    if legs_roll:
        lr = np.array(legs_roll)
        print(f"standing roll: trunk (gravity) {lr[:, 0].mean():+.2f} deg; legs by the readings {lr[:, 1].mean():+.2f} (left sole {lr[:, 2].mean():+.2f}, "
              f"right {lr[:, 3].mean():+.2f}); gravity minus legs {np.mean(lr[:, 0] - lr[:, 1]):+.2f} deg (+ = left side down; the robot, jig IMU mount: right side down 2.6 to 3.8)")
    st_tau = torch.stack(stand_tau).mean(0).cpu().numpy()
    print("standing |torque| N.m, left/right: " + ", ".join(
        f"{n[5:]} {st_tau[names.index(n)]:.3f}/{st_tau[names.index(n.replace('left', 'right'))]:.3f}"
        for n in names if n.startswith("left_")))
    se = np.degrees(torch.stack(stand_err).mean(0).cpu().numpy())
    print("standing target minus joint, deg, left / right mirrored (sign flipped): " + ", ".join(
        f"{n[5:]} {se[term_names.index(n)]:+.1f}/{-se[term_names.index(n.replace('left', 'right'))]:+.1f}"
        for n in term_names if n.startswith("left_")))
    print(f"checkpoint {args.checkpoint}; legs {os.environ.get('LEGS_ALPHA', '0.84')} head {os.environ.get('HEAD_ALPHA', '0.5')}; "
          f"friction {os.environ.get('DUKKI_FRICTION', 'task default')}; {args.per} robots per speed, {window:.1f} s measured")
    for i, label in enumerate(de.SCENARIOS):
        sel = (gid == i) & ~fell
        cpu_sel = sel.cpu()
        if not sel.any():
            print(f"{label}: all fell")
            continue
        speed = float(vx[sel].mean())
        step_rate = float(touch[sel].sum(1).mean() / window)
        step_len = speed / step_rate if step_rate > 0 else float("nan")
        p95 = np.percentile(qd_all[:, cpu_sel].numpy(), 95, axis=(0, 1))
        lim_pct = lim_all[:, cpu_sel].mean((0, 1)).numpy() * 100
        fast_pct = fast_all[:, cpu_sel].mean((0, 1)).numpy() * 100
        r = rates[:, sel].pow(2).mean((0, 1)).sqrt().cpu().numpy()
        terms_mean = rew[:, sel].mean((0, 1)).cpu().numpy()
        legs = [j for j, nm in enumerate(names) if any(s in nm for s in ("hip", "knee", "ankle"))]
        top = sorted(legs, key=lambda j: -lim_pct[j])[:3]
        topq = sorted(legs, key=lambda j: -p95[j])[:3]
        res = dict(command=list(de.SCENARIOS[label]), speed=speed, side_speed=float(vy[sel].mean()), net_speed=float(net[sel].mean()),
                   along_start_heading=float(along[sel].mean()), heading_change_deg=float(torch.rad2deg(turned[sel]).mean()), yaw_rate=float(yaw_rate[sel].mean()), falls=int((fell & (gid == i)).sum()),
                   step_rate=step_rate, step_length=step_len,
                   double_support=float(both_down[sel].mean() / samples), air_time_share=float(air[sel].mean() / samples),
                   joint_speed_p95={names[j]: float(p95[j]) for j in legs},
                   above_identified_pct={names[j]: float(fast_pct[j]) for j in legs},
                   at_torque_limit_pct={names[j]: float(lim_pct[j]) for j in legs},
                   trunk_rate_rms=dict(roll=float(r[0]), pitch=float(r[1]), yaw=float(r[2])),
                   action_change=float(dact[:, sel].mean()),
                   rewards={terms[k]: float(terms_mean[k]) for k in range(len(terms))})
        if corr_mean is not None:
            res["hold_correction_mean"] = float(corr_mean[sel].mean())
            res["hold_at_cap_pct"] = float(cap_share[sel].mean() * 100)
            print(f"   hold kp {hold[0]} cap {hold[1]}: correction mean {res['hold_correction_mean']:.3f} rad/s, at the cap {res['hold_at_cap_pct']:.0f}% of the time")
        out[label] = res
        print(f"{label}: reached {speed:.3f} m/s, sideways {res['side_speed']:+.3f} (straight-line {res['net_speed']:.3f}, along the start heading {res['along_start_heading']:.3f},"
              f" heading changed {res['heading_change_deg']:.0f} deg, turn rate {res['yaw_rate']:+.2f} rad/s), falls {res['falls']}/{args.per}; steps {step_rate:.2f}/s, step {step_len * 100:.1f} cm, "
              f"double support {res['double_support'] * 100:.0f}%; trunk rms roll {r[0]:.2f} pitch {r[1]:.2f} yaw {r[2]:.2f}; "
              f"action change {res['action_change']:.3f}")
        print("   joint speed p95 (rad/s): " + ", ".join(f"{names[j]} {p95[j]:.1f}" for j in topq)
              + f"; time above {IDENTIFIED} rad/s, worst joint {max(fast_pct[j] for j in legs):.1f}%")
        print("   at torque limit (% of time): " + ", ".join(f"{names[j]} {lim_pct[j]:.1f}" for j in top))
        print("   rewards /s: " + ", ".join(f"{terms[k]} {terms_mean[k]:+.2f}" for k in np.argsort(-np.abs(terms_mean))[:8]))
    if args.json:
        with open(args.json, "w") as fh:
            json.dump({"checkpoint": args.checkpoint, "env": {k: v for k, v in os.environ.items() if k.startswith(("DUKKI_", "LEGS_", "HEAD_", "TASK"))},
                       "results": out}, fh, indent=1)
    env.close()


if __name__ == "__main__":
    main()
