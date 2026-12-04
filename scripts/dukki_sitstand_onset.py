#!/usr/bin/env python3
"""How much a sit-stand checkpoint shuffles at the start of each sit and each rise.

On the robot the sit-stand policies (9248, softcap2 10250) start both the sit and the rise with a
shake and a shuffle of the feet (02/12/2026). In simulation the trunk twists to and fro at up to
2.6 rad/s in yaw in the first second of a sit (runs/videos/sitstand-softcap2-10250). This runs many
robots through a fixed sequence of posture commands (stand, sit, stand, sit, stand), robot-like
(robotd's leg and head filters, pushes off, head command at zero), and for every transition
reports, over the first ONSET_S after the command and over the whole transition (TRANSITION_S):

  yaw rms / peak    the trunk's yaw rate (gyro frame), RMS and peak [rad/s]
  yaw reversals     sign changes of the yaw rate while it is above 0.3 rad/s
  roll rms          the trunk's roll rate, RMS [rad/s]
  heading change    net change of heading over the window [deg]
  foot path         horizontal path of both soles added together [mm]
  foot shift        the larger of the two soles' net horizontal move [mm]
  foot lifts        sole lift-offs (contact lost), both feet
  leg dtarget       the legs' largest change of filtered target in a tick, mean over ticks [rad]
  int feet v2       the soles' squared speed summed over the window, times dt (DUKKI_SIT_STILL_FEET's cost) [m^2/s]
  int yaw2          the trunk's squared yaw rate summed over the window, times dt [rad^2/s]

and the same quantities while holding a posture (the second before each change) for reference.

    DUKKI_KP=1 DUKKI_KD=0.05 DUKKI_KD_RANGE=0.07,0.07 DUKKI_CALIBRATION_SPREAD=0 DUKKI_FRICTION=0.8,1.1 \\
      uv run scripts/dukki_sitstand_onset.py --task Mjlab-SitStand-Flat-Backlash-Dukki --checkpoint path/model_N.pt
"""

from __future__ import annotations

import argparse
import re
from dataclasses import asdict, fields

import torch

import mjlab_microduck.tasks  # noqa: F401  (registers tasks)
from mjlab_microduck.tasks.dukki import check_cfg_matches_run
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
from rsl_rl.runners import OnPolicyRunner

ONSET_S = 1.0
TRANSITION_S = 3.0
HOLD_S = 1.0
YAW_REVERSAL_MIN = 0.3  # [rad/s]
SEQUENCE = [("stand", 0.0, 3.0), ("sit", 1.0, 5.0), ("stand", 0.0, 5.0), ("sit", 1.0, 5.0), ("stand", 0.0, 5.0)]
LEG = re.compile(r".*(hip|knee|ankle).*")


class Window:
    """Accumulates the measures over one window of ticks for every robot."""

    def __init__(self, n, device):
        z = lambda: torch.zeros(n, device=device)  # noqa: E731
        self.ticks = 0
        self.yaw_sq, self.yaw_peak, self.reversals, self.roll_sq = z(), z(), z(), z()
        self.path, self.lifts, self.dtarget = z(), z(), z()
        self.feet_v2, self.dt = z(), 0.0
        self.heading0 = self.feet0 = self.last_sign = None
        self.heading = self.shift = None

    def step(self, wz, wx, heading, feet_xy, prev_feet_xy, lifted, dtarget, feet_v2, dt):
        if self.heading0 is None:
            self.heading0, self.feet0 = heading.clone(), feet_xy.clone()
            self.last_sign = torch.zeros_like(wz)
        self.ticks += 1
        self.dt = dt
        self.feet_v2 += feet_v2 * dt
        self.yaw_sq += wz**2
        self.yaw_peak = torch.maximum(self.yaw_peak, wz.abs())
        self.roll_sq += wx**2
        sign = torch.where(wz.abs() > YAW_REVERSAL_MIN, torch.sign(wz), torch.zeros_like(wz))
        self.reversals += ((sign != 0) & (self.last_sign != 0) & (sign != self.last_sign)).float()
        self.last_sign = torch.where(sign != 0, sign, self.last_sign)
        self.path += (feet_xy - prev_feet_xy).norm(dim=-1).sum(dim=-1)
        self.lifts += lifted.float().sum(dim=-1)
        self.dtarget += dtarget
        d = torch.atan2(torch.sin(heading - self.heading0), torch.cos(heading - self.heading0))
        self.heading = d.abs()
        self.shift = (feet_xy - self.feet0).norm(dim=-1).amax(dim=-1)

    def summary(self):
        t = max(self.ticks, 1)
        return {
            "yaw rms": (self.yaw_sq / t).sqrt(),
            "yaw peak": self.yaw_peak,
            "yaw reversals": self.reversals,
            "roll rms": (self.roll_sq / t).sqrt(),
            "heading change deg": torch.rad2deg(self.heading),
            "foot path mm": self.path * 1000,
            "foot shift mm": self.shift * 1000,
            "foot lifts": self.lifts,
            "leg dtarget rad": self.dtarget / t,
            "int feet v2": self.feet_v2,
            "int yaw2": self.yaw_sq * self.dt,
        }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", default="Mjlab-SitStand-Flat-Backlash-Dukki")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--envs", type=int, default=256)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--legs-lowpass", type=float, default=0.84, help="robotd's leg filter (1: off)")
    ap.add_argument("--head-lowpass", type=float, default=0.5, help="robotd's head filter (1: off)")
    args = ap.parse_args()

    cfg = load_env_cfg(args.task)
    cfg.scene.num_envs = args.envs
    cfg.episode_length_s = sum(s[2] for s in SEQUENCE) + 10.0
    ground = cfg.events["set_ground_state"]
    for key in ("face_down", "face_up", "sitting", "standing"):
        ground.params[f"{key}_prob"] = 1.0 if key == "standing" else 0.0
    removed = [k for k in cfg.events if "push" in k or "topple" in k or k in ("seated_tip", "seated_head_jerk")]
    for name in removed:
        del cfg.events[name]
    for name in [k for k, t in cfg.curriculum.items() if (t.params or {}).get("event_name") in removed + ["set_ground_state"]]:
        del cfg.curriculum[name]
    for term in cfg.commands.values():
        term.resampling_time_range = (1e6, 1e6)
    from mjlab_microduck.tasks.lowpass_action import LowPassJointPositionActionCfg

    a = cfg.actions["joint_pos"]
    kept = {f.name: getattr(a, f.name) for f in fields(a) if f.init and f.name not in ("lowpass", "lowpass_range")}
    cfg.actions["joint_pos"] = LowPassJointPositionActionCfg(
        **kept, lowpass={r".*(hip|knee|ankle).*": args.legs_lowpass, r"(neck|head)_.*": args.head_lowpass}
    )
    check_cfg_matches_run(cfg, args.checkpoint)
    cfg.seed = args.seed
    torch.manual_seed(args.seed)
    env = ManagerBasedRlEnv(cfg=cfg, device=args.device)
    rl_cfg = load_rl_cfg(args.task)
    wrapped = RslRlVecEnvWrapper(env, clip_actions=rl_cfg.clip_actions)
    runner = (load_runner_cls(args.task) or OnPolicyRunner)(wrapped, asdict(rl_cfg), device=args.device)
    runner.load(args.checkpoint, map_location=args.device)
    policy = runner.get_inference_policy(device=args.device)

    env.reset(seed=args.seed)
    obs = wrapped.get_observations()
    robot = env.scene["robot"]
    act = robot.actuators[0]
    term = env.action_manager.get_term("joint_pos")
    legs = torch.tensor([bool(LEG.match(n)) for n in term._target_names], device=env.device)
    feet, _ = robot.find_sites(("left_foot", "right_foot"), preserve_order=True)
    contact = env.scene.sensors["feet_ground_contact"]
    twist = env.command_manager.get_term("twist")
    n, dt = args.envs, env.step_dt

    def pin(flag):
        twist.vel_command_b[:] = torch.tensor([flag, 0.0, 0.0], device=env.device)
        for name in ("head_pose", "body_pose"):
            if name in env.command_manager.active_terms:
                env.command_manager.get_term(name)._command[:] = 0.0

    results = []  # (label, window name, summary)
    prev_target = None
    prev_feet = robot.data.site_pos_w[:, feet, :2].clone()
    prev_found = (contact.data.found.view(n, 2, -1) > 0).any(dim=-1)
    alive = torch.ones(n, dtype=torch.bool, device=env.device)
    with torch.no_grad():
        for k, (name, flag, secs) in enumerate(SEQUENCE):
            steps = int(round(secs / dt))
            onset, whole, hold = Window(n, env.device), Window(n, env.device), Window(n, env.device)
            for i in range(steps):
                pin(flag)
                obs, _, dones, _ = wrapped.step(policy(obs))
                alive &= ~dones.bool()
                w = torch.nan_to_num(robot.data.root_link_ang_vel_b, nan=0.0)
                feet_xy = robot.data.site_pos_w[:, feet, :2]
                found = (contact.data.found.view(n, 2, -1) > 0).any(dim=-1)
                target = term._previous if hasattr(term, "_previous") else term.processed_actions
                dtarget = torch.zeros(n, device=env.device) if prev_target is None else (target - prev_target)[:, legs].abs().amax(dim=1)
                prev_target = target.clone()
                feet_v2 = torch.nan_to_num(robot.data.site_lin_vel_w[:, feet], nan=0.0).pow(2).sum(dim=(1, 2))
                args_ = (w[:, 2], w[:, 0], robot.data.heading_w, feet_xy, prev_feet, prev_found & ~found, dtarget, feet_v2, dt)
                t = (i + 1) * dt
                if k > 0 and t <= ONSET_S:
                    onset.step(*args_)
                if k > 0 and t <= TRANSITION_S:
                    whole.step(*args_)
                if t > secs - HOLD_S:
                    hold.step(*args_)
                prev_feet, prev_found = feet_xy.clone(), found
            label = f"{k}:{name}"
            if k > 0:
                results.append((label, f"first {ONSET_S:.1f} s", onset.summary()))
                results.append((label, f"first {TRANSITION_S:.1f} s", whole.summary()))
            results.append((label, f"hold, last {HOLD_S:.1f} s", hold.summary()))

    print(f"== {args.checkpoint} on {args.task}, {n} robots, legs filter {args.legs_lowpass}, head {args.head_lowpass}, "
          f"{int(alive.sum())} without a reset")
    keys = list(results[0][2].keys())
    print(f"{'segment':10s} {'window':16s} " + " ".join(f"{k:>20s}" for k in keys))
    for label, window, s in results:
        cells = []
        for key in keys:
            v = s[key][alive]
            cells.append(f"{v.median():8.3g} ({v.quantile(0.9):7.3g})")
        print(f"{label:10s} {window:16s} " + " ".join(f"{c:>20s}" for c in cells))
    print("(median (90%) over robots)")
    env.close()


if __name__ == "__main__":
    main()
