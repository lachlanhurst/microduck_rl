#!/usr/bin/env python3
"""Why does a fast walk fall forwards? Slipping feet or legs that do not keep up (03/12/2026).

fastE 19000 on the robot walks fast but sometimes falls forwards (the user, 03/12/2026). One group of robots per
(plan, speed), robot-like (robotd's filters, legs ``LEGS_ALPHA`` default 0.84, head 0.5; pushes off). Plans, after
2 s standing:

- ``ramp``:  1 s ramp to the speed, held 10 s
- ``step``:  the speed at once (a pad stick pushed straight to the end), held 10 s
- ``stop``:  1 s ramp, 4 s at the speed, then zero at once (stick released), 3 s
- ``flick``: the speed at once, 4 s, then zero at once, 3 s
- ``slow``:  1 s ramp, 4 s at the speed, then 0.3 m/s at once, 3 s

For each robot that falls: when (and in which part of the plan), which way (trunk pitched forwards or back at the
last tick before the reset), and over the 0.5 s before it: the soles' slip (horizontal speed of a sole while in
contact; max and mean over stance ticks), the legs' tracking error (filtered target minus joint;
max over knees, hip pitch, ankles; at kp 1 the policy aims 50 to 90 deg past the joint for torque even walking
calmly, so this is no measure of lag), the share of ticks a leg motor is at its torque limit (clamp or back-EMF law at
that speed), and the peak leg joint speed. The same figures for the robots that stayed up, over the whole run, set
the baseline. ``--foot-mu`` fixes the sole friction (training draws 0.7 to 1.3; the sole geoms have contact
priority, so theirs is the friction used), ``--vin`` the supply voltage (training draws 21 to 25.2 V; lower is a
slower, weaker servo at speed).

    DUKKI_CRITIC_PHYSICS=1 DUKKI_KP=1 DUKKI_KD=0.07 DUKKI_CALIBRATION_SPREAD=0 DUKKI_FRICTION=0.8,1.1 \\
        uv run python scripts/dukki_fall_probe.py --checkpoint CKPT [--plans ramp,step,stop,flick] \\
        [--speeds 0.6,0.8,1.0] [--foot-mu 0.5] [--vin 21] [--json out]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from dataclasses import fields

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402
import torch  # noqa: E402

import dukki_eval as de  # noqa: E402

STAND_S = 2.0
PLANS = {  # list of (start time after standing, vx as a share of the group's speed or an absolute value, ramp s)
    "ramp": dict(total=11.0, segs=[(0.0, "v", 1.0)]),
    "step": dict(total=10.0, segs=[(0.0, "v", 0.0)]),
    "stop": dict(total=8.0, segs=[(0.0, "v", 1.0), (5.0, 0.0, 0.0)]),
    "flick": dict(total=7.0, segs=[(0.0, "v", 0.0), (4.0, 0.0, 0.0)]),
    "slow": dict(total=8.0, segs=[(0.0, "v", 1.0), (5.0, 0.3, 0.0)]),
}
WIN_S = 0.5
SLIP_V = 0.05  # m/s: a sole moving faster than this while in contact counts as slipping
_load = de.load_env_cfg


def _cfg(task):
    cfg = _load(task)
    from mjlab_microduck.tasks.lowpass_action import LowPassJointPositionActionCfg

    legs = float(os.environ.get("LEGS_ALPHA", "0.84"))
    head = float(os.environ.get("HEAD_ALPHA", "0.5"))
    if legs < 1.0 or head < 1.0:
        a = cfg.actions["joint_pos"]
        kept = {f.name: getattr(a, f.name) for f in fields(a) if f.init and f.name not in ("lowpass", "lowpass_range")}
        cfg.actions["joint_pos"] = LowPassJointPositionActionCfg(
            **kept, lowpass={r".*(hip|knee|ankle).*": legs, r"(neck|head)_.*": head})
    mu = os.environ.get("PROBE_FOOT_MU")
    if mu is not None and "foot_friction" in cfg.events:
        cfg.events["foot_friction"].params["ranges"] = (float(mu), float(mu))
    return cfg


de.load_env_cfg = _cfg


def _model(act):
    bam = act._bam_model
    inner = getattr(bam, "actuator", None)
    return getattr(inner, "model", None) or bam.model


def command_at(plan, v, t):
    """Forward command at time t after the standing period; and the plan phase index."""
    segs = PLANS[plan]["segs"]
    cur, phase = 0.0, -1
    prev = 0.0
    for i, (t0, val, ramp) in enumerate(segs):
        if t < t0:
            break
        target = v if val == "v" else float(val)
        if ramp > 0.0 and t < t0 + ramp:
            cur = prev + (target - prev) * (t - t0) / ramp
        else:
            cur = target
        prev, phase = target, i
    return cur, phase


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--plans", default="ramp,step,stop,flick")
    ap.add_argument("--speeds", default="0.6,0.8,1.0")
    ap.add_argument("--per", type=int, default=48)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--foot-mu", type=float, help="fixed sole friction (training: 0.7 to 1.3)")
    ap.add_argument("--vin", type=float, help="fixed supply voltage, V (training: 21 to 25.2)")
    ap.add_argument("--json")
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    if args.foot_mu is not None:
        os.environ["PROBE_FOOT_MU"] = str(args.foot_mu)

    plans = args.plans.split(",")
    speeds = [float(v) for v in args.speeds.split(",")]
    groups = [(p, v) for p in plans for v in speeds]
    de.SCENARIOS = {f"{p} {v:.2f}": (v, 0.0, 0.0) for p, v in groups}
    total = STAND_S + max(PLANS[p]["total"] for p in plans)
    torch.manual_seed(args.seed)
    env, wrapped, runner, _ = de.build(os.environ.get("TASK", "Mjlab-Velocity-Flat-Backlash-Dukki"), args.per, total,
                                       device=args.device)
    runner.load(args.checkpoint, map_location=env.device)
    policy = runner.get_inference_policy(device=env.device)
    wrapped.reset()
    env.reset(seed=args.seed)
    robot = env.scene["robot"]
    act = robot.actuators[0]
    if args.vin is not None:
        act.vin_tensor[:] = args.vin
    m = _model(act)
    kt, R, ke, tlim = m.kt.value, m.R.value, m.ke.value, m.torque_limit.value
    names = [nm.split("/")[-1] for nm in act.target_names]
    jids = act._target_ids_list
    legs = [j for j, nm in enumerate(names) if any(s in nm for s in ("hip", "knee", "ankle"))]
    trk_names = [nm for nm in names if any(s in nm for s in ("knee", "hip_pitch", "ankle"))]
    term = env.action_manager.get_term("joint_pos")
    tnames = [nm.split("/")[-1] for nm in term._target_names]
    tcols = [tnames.index(nm) for nm in trk_names]
    jpos_ids = torch.arange(robot.data.joint_pos.shape[1], device=env.device)[term._target_ids][tcols]
    site_ids = [robot.site_names.index(s) for s in ("left_foot", "right_foot")]
    feet = env.scene["feet_ground_contact"]
    n, dt = env.num_envs, env.step_dt
    gid = torch.arange(n, device=env.device) // args.per
    W = int(round(WIN_S / dt))
    buf = {k: torch.zeros(W, n, device=env.device) for k in ("slip", "stance", "slipping", "err", "lim", "qd", "pitch")}
    fell = torch.zeros(n, dtype=torch.bool, device=env.device)
    fall_t = torch.full((n,), float("nan"), device=env.device)
    fall_phase = torch.full((n,), -2, dtype=torch.long, device=env.device)
    fall_fwd = torch.zeros(n, dtype=torch.bool, device=env.device)
    pre = {k: torch.full((n,), float("nan"), device=env.device) for k in ("slip_max", "slip_share", "err_max", "lim_share", "qd_max", "pitch")}
    # Whole-run figures for the robots that stay up, from the plan's start
    run = {k: torch.zeros(n, device=env.device) for k in ("stance", "slipping", "lim", "ticks")}
    run_err_max = torch.zeros(n, device=env.device)
    run_slip_max = torch.zeros(n, device=env.device)
    run_pitch_fwd_max = torch.zeros(n, device=env.device)
    steps = int(round(total / dt))
    obs = wrapped.get_observations()
    plan_of = [groups[int(g)][0] for g in gid.tolist()]
    v_of = [groups[int(g)][1] for g in gid.tolist()]
    with torch.no_grad():
        for k in range(steps):
            t = k * dt
            tp = t - STAND_S
            c = torch.zeros(n, 3, device=env.device)
            phases = torch.full((n,), -1, dtype=torch.long, device=env.device)
            if tp >= 0.0:
                vals, ph = zip(*(command_at(plan_of[i], v_of[i], tp) for i in range(0, n, args.per)))
                c[:, 0] = torch.tensor(vals, device=env.device).repeat_interleave(args.per)
                phases = torch.tensor(ph, device=env.device).repeat_interleave(args.per)
            de.pin_commands(env, c)
            action = policy(obs)
            obs, _, dones, extras = wrapped.step(action)
            timeouts = extras.get("time_outs", torch.zeros_like(dones))
            new = dones.bool() & ~timeouts.bool() & ~fell
            if new.any():
                # The buffer holds the 0.5 s before this step's reset.
                stance = buf["stance"].sum(0).clamp(min=1)
                pre["slip_max"][new] = buf["slip"].max(0).values[new]
                pre["slip_share"][new] = (buf["slipping"].sum(0) / stance)[new]
                pre["err_max"][new] = buf["err"].max(0).values[new]
                pre["lim_share"][new] = buf["lim"].mean(0)[new]
                pre["qd_max"][new] = buf["qd"].max(0).values[new]
                last = buf["pitch"][(k - 1) % W]
                pre["pitch"][new] = last[new]
                fall_fwd[new] = last[new] > 0.0
                fall_t[new] = tp
                fall_phase[new] = phases[new]
                fell |= new
            # Readings after this step (for robots still up)
            g = robot.data.projected_gravity_b
            pitch = torch.atan2(g[:, 0], -g[:, 2])  # + = trunk pitched forwards (nose down)
            contact = feet.data.found[..., 0] > 0 if feet.data.found.dim() == 3 else feet.data.found > 0
            sv = torch.linalg.norm(robot.data.site_lin_vel_w[:, site_ids, :2], dim=-1)  # (n, 2)
            slip = (sv * contact.float()).max(1).values
            n_st = contact.float().sum(1)
            n_slip = ((sv > SLIP_V) & contact).float().sum(1)
            err = (term._processed_actions[:, tcols] - robot.data.joint_pos[:, jpos_ids]).abs().max(1).values
            qd = robot.data.joint_vel[:, jids]
            tau = act.reported_torque.abs() if getattr(act, "reported_torque", None) is not None else \
                env.sim.data.qfrc_actuator[:, act._dof_ids].abs()
            v_lim = ((kt / R) * (act.vin_tensor - ke * qd.abs())).clamp(min=0.0)
            lim = torch.minimum(v_lim, torch.full_like(v_lim, tlim))
            at_lim = (tau[:, legs] >= 0.95 * lim[:, legs]).any(1).float()
            i = k % W
            buf["slip"][i], buf["stance"][i], buf["slipping"][i] = slip, n_st, n_slip
            buf["err"][i], buf["lim"][i], buf["qd"][i] = err, at_lim, qd[:, legs].abs().max(1).values
            buf["pitch"][i] = pitch
            if tp >= 0.0:
                up = (~fell).float()
                run["stance"] += n_st * up
                run["slipping"] += n_slip * up
                run["lim"] += at_lim * up
                run["ticks"] += up
                run_err_max = torch.where(fell, run_err_max, torch.maximum(run_err_max, err))
                run_slip_max = torch.where(fell, run_slip_max, torch.maximum(run_slip_max, slip))
                run_pitch_fwd_max = torch.where(fell, run_pitch_fwd_max, torch.maximum(run_pitch_fwd_max, pitch))

    print(f"checkpoint {args.checkpoint}; legs {os.environ.get('LEGS_ALPHA', '0.84')}; joint friction "
          f"{os.environ.get('DUKKI_FRICTION', 'task default')}; sole friction {args.foot_mu if args.foot_mu is not None else '0.7-1.3 (training draw)'}; "
          f"supply {args.vin if args.vin is not None else '21-25.2 (training draw)'} V; {args.per} robots per group")
    print("Falls: count (forwards); for the fallen, over the 0.5 s before: sole slip max m/s / share of stance ticks slipping "
          f"(> {SLIP_V} m/s), tracking error max deg, share of ticks a leg motor at its limit, leg joint speed max rad/s; "
          "when (s after standing, by plan part). Robots that stayed up: the same over the run (slip max, share slipping, "
          "error max, at limit), and their peak forward pitch.")
    out = {}
    up_all = ~fell
    for gi, (p, v) in enumerate(groups):
        sel = gid == gi
        f = fell & sel
        u = up_all & sel
        label = f"{p} {v:.2f}"
        nf, nfw = int(f.sum()), int((f & fall_fwd).sum())
        res = dict(plan=p, speed=v, falls=nf, forwards=nfw)
        line = f"{label:11s} falls {nf:2d}/{args.per} ({nfw} fwd)"
        if nf:
            fd = {k: pre[k][f].cpu().numpy() for k in pre}
            ph = fall_phase[f].cpu().numpy()
            tt = fall_t[f].cpu().numpy()
            res.update({k + "_median": float(np.median(fd[k])) for k in fd})
            res["fall_times"] = [round(float(x), 2) for x in sorted(tt)]
            res["fall_phases"] = {int(q): int((ph == q).sum()) for q in np.unique(ph)}
            line += (f" | before: slip {np.median(fd['slip_max']):.2f} / {np.median(fd['slip_share']) * 100:.0f}%, "
                     f"err {math.degrees(np.median(fd['err_max'])):.0f} deg, at limit {np.median(fd['lim_share']) * 100:.0f}%, "
                     f"qd {np.median(fd['qd_max']):.1f}; at t {np.median(tt):.1f} s (part {', '.join(f'{int(q)}:{int((ph == q).sum())}' for q in np.unique(ph))})")
        if u.any():
            share = (run["slipping"][u] / run["stance"][u].clamp(min=1)).cpu().numpy()
            lim_s = (run["lim"][u] / run["ticks"][u].clamp(min=1)).cpu().numpy()
            res.update(up_slip_max_median=float(run_slip_max[u].median()), up_slip_share=float(np.median(share)),
                       up_err_max_median=float(run_err_max[u].median()), up_lim_share=float(np.median(lim_s)),
                       up_pitch_fwd_max_median=float(run_pitch_fwd_max[u].median()))
            line += (f" || up: slip {res['up_slip_max_median']:.2f} / {res['up_slip_share'] * 100:.0f}%, err "
                     f"{math.degrees(res['up_err_max_median']):.0f} deg, at limit {res['up_lim_share'] * 100:.1f}%, "
                     f"pitch fwd max {math.degrees(res['up_pitch_fwd_max_median']):.0f} deg")
        print(line)
        out[label] = res
    print(f"TOTAL falls {int(fell.sum())}/{n}, forwards {int((fell & fall_fwd).sum())}")
    if args.json:
        with open(args.json, "w") as fh:
            json.dump({"checkpoint": args.checkpoint, "foot_mu": args.foot_mu, "vin": args.vin,
                       "env": {k: v for k, v in os.environ.items() if k.startswith(("DUKKI_", "LEGS_", "HEAD_", "TASK"))},
                       "results": out}, fh, indent=1)
    env.close()


if __name__ == "__main__":
    main()
