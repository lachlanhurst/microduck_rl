"""PPO with the left-right mirror loss on the Dukki walk (27/11/2026, walking straight and turning evenly).

mpush2 12750 in simulation, on a model whose two sides mirror (its centre of mass is 0.3 mm off the
midline, and each leg's joints mirror the other's with every sign flipped: tasks/symmetry.py), turns
left more slowly than right while walking (+0.36 against -0.57 rad/s for +-0.5 at 0.5 m/s) and sidesteps
left faster than right while walking forwards (+0.19 against -0.15 m/s for +-0.3 at 0.2 m/s): the policy
itself is lopsided. The mirror loss (rsl_rl's symmetry extension with tasks/symmetry.py's
``microduck_vel_symmetry``) adds the mean squared difference between the actor's mean action for each
observation's mirror image and the mirror image of its action for the observation to the PPO loss, so the
policy answers a mirrored situation with the mirrored action. Logged as Loss/symmetry (rad^2).

    DUKKI_MIRROR=coef  weight on that loss (default 1.0)
    uv run train ... --agent.algorithm.class-name mjlab_microduck.tasks.mirror_ppo:MirrorPPO
"""
from __future__ import annotations

import os

from rsl_rl.algorithms.ppo import PPO

from mjlab_microduck.tasks.symmetry import SYMMETRY_CFG


class MirrorPPO(PPO):
    @staticmethod
    def construct_algorithm(obs, env, cfg, device):
        coef = float(os.environ.get("DUKKI_MIRROR", "1.0"))
        if coef < 0.0:
            raise ValueError(f"DUKKI_MIRROR must be >= 0; got {coef}")
        cfg["algorithm"]["symmetry_cfg"] = {**SYMMETRY_CFG, "use_mirror_loss": True, "mirror_loss_coeff": coef}
        return PPO.construct_algorithm(obs, env, cfg, device)  # resolves class_name to this class
