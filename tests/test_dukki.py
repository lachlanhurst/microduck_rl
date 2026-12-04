"""Dukki (J288) robot, actuator and task variants."""

from __future__ import annotations

import numpy as np
import pytest
import torch

# Tasks first, as mjlab's plugin entry point does: importing the robot modules
# first would make mjlab load the task package while they are half-imported.
import mjlab_microduck.tasks  # noqa: F401
from mjlab_microduck.robot import dukki_constants as dk
from mjlab_microduck.robot import microduck_constants as mc

CAD_SPECS = [
    mc.get_walk_spec,
    mc.get_standup_spec,
    mc.get_allcollisions_spec,
    mc.get_walk_backlash_spec,
    mc.get_backlash_spec,
    mc.get_allcollisions_backlash_spec,
]
DUKKI_SPECS = [
    dk.get_dukki_walk_spec,
    dk.get_dukki_standup_spec,
    dk.get_dukki_allcollisions_spec,
    dk.get_dukki_walk_backlash_spec,
    dk.get_dukki_backlash_spec,
    dk.get_dukki_allcollisions_backlash_spec,
]
CAD_MASS = 1.0848  # the Fusion inertials and the 143 g heat-shrunk battery, without cables and fasteners


def _physical(inertia):
    """Inertias positive and meeting the triangle inequality."""
    s = inertia.sum(axis=1, keepdims=True)
    return (inertia > 0).all() and (2 * inertia <= s + 1e-12).all()


@pytest.mark.parametrize("spec_fn", CAD_SPECS)
def test_cad_mass_on_every_model(spec_fn):
    """Every MJCF carries the Fusion inertials: 1.074 kg, without cables and fasteners."""
    model = spec_fn().compile()
    assert model.body_mass.sum() == pytest.approx(CAD_MASS, abs=0.001)
    assert _physical(model.body_inertia[1:])


@pytest.mark.parametrize("cad_fn, dukki_fn", list(zip(CAD_SPECS, DUKKI_SPECS)))
def test_unmodelled_mass_spread_by_mass(cad_fn, dukki_fn):
    """Cables and fasteners scale every body alike; no centre of mass moves."""
    a, b = cad_fn().compile(), dukki_fn().compile()
    k = 1.0 + dk.UNMODELLED_MASS / a.body_mass.sum()
    assert b.body_mass.sum() == pytest.approx(CAD_MASS + dk.UNMODELLED_MASS, abs=0.001)
    np.testing.assert_allclose(b.body_mass, a.body_mass * k, rtol=1e-9, atol=1e-12)
    np.testing.assert_allclose(b.body_inertia, a.body_inertia * k, rtol=1e-6, atol=1e-15)
    np.testing.assert_allclose(b.body_ipos, a.body_ipos, atol=1e-12)
    assert _physical(b.body_inertia[1:])


def test_unmodelled_mass_reverts_at_zero():
    cad = mc.get_walk_spec().compile()
    model = dk.add_unmodelled_mass(mc.get_walk_spec(), mass=0.0).compile()
    np.testing.assert_array_equal(model.body_mass, cad.body_mass)
    np.testing.assert_array_equal(model.body_inertia, cad.body_inertia)


def test_dukki_models_use_the_dukki_specs():
    for name, (spec_fn, _) in dk._DUKKI_MODELS.items():
        assert spec_fn in DUKKI_SPECS, name


@pytest.mark.parametrize("cad_fn, dukki_fn", list(zip(CAD_SPECS, DUKKI_SPECS)))
def test_head_roll_limited_on_every_dukki_model(cad_fn, dukki_fn):
    """head_roll narrowed to ±HEAD_ROLL_LIMIT_DEG; every other actuated joint to the
    MJCF's range narrowed by the measured travel; passive and free joints as the MJCF has them."""
    a, b = cad_fn().compile(), dukki_fn().compile()
    j = b.joint(dk.HEAD_ROLL_JOINT).id
    limit = np.radians(dk.HEAD_ROLL_LIMIT_DEG)
    np.testing.assert_allclose(b.jnt_range[j], [-limit, limit], atol=1e-12)
    assert a.jnt_range[j][1] > limit  # the MJCF's own range is wider (±25 degrees)
    for k in range(b.njnt):
        name = b.joint(k).name
        if k == j:
            continue
        if name in dk.JOINT_TRAVEL_DEG:
            lo, hi = np.radians(dk.JOINT_TRAVEL_DEG[name])
            want = [max(a.jnt_range[k][0], lo), min(a.jnt_range[k][1], hi)]
            np.testing.assert_allclose(b.jnt_range[k], want, atol=1e-12, err_msg=name)
        else:
            np.testing.assert_array_equal(b.jnt_range[k], a.jnt_range[k], err_msg=name)


def test_joint_travel_only_narrows_and_reverts():
    """The measured travel never widens a joint, and APPLY_JOINT_TRAVEL = False keeps the MJCF's ranges."""
    cad = mc.get_walk_spec().compile()
    model = dk.limit_joint_travel(mc.get_walk_spec()).compile()
    assert (model.jnt_range[:, 0] >= cad.jnt_range[:, 0] - 1e-12).all()
    assert (model.jnt_range[:, 1] <= cad.jnt_range[:, 1] + 1e-12).all()
    neck = model.joint("neck_pitch").id
    assert model.jnt_range[neck][1] == pytest.approx(np.radians(dk.JOINT_TRAVEL_DEG["neck_pitch"][1]))
    assert model.jnt_range[neck][1] < cad.jnt_range[neck][1]  # the MJCF's +60 is past the real stop
    dk.APPLY_JOINT_TRAVEL = False
    try:
        unchanged = dk.limit_joint_travel(mc.get_walk_spec()).compile()
        np.testing.assert_array_equal(unchanged.jnt_range, cad.jnt_range)
        assert dk.target_clip_rad() == {dk.HEAD_ROLL_JOINT: pytest.approx((-limit_15(), limit_15()))}
    finally:
        dk.APPLY_JOINT_TRAVEL = True


def limit_15() -> float:
    return float(np.radians(dk.HEAD_ROLL_LIMIT_DEG))


def test_target_clip_matches_the_firmware():
    """The clip is the firmware's safety::target_ranges: 3 degrees inside the travel,
    within ±pi, head roll at ±15; and the home pose lies inside it."""
    clip = dk.target_clip_rad()
    assert set(clip) == set(dk.JOINT_TRAVEL_DEG)
    lo, hi = dk.JOINT_TRAVEL_DEG["left_knee"]
    assert clip["left_knee"] == pytest.approx(tuple(np.radians([lo + 3.0, hi - 3.0])))
    assert clip["left_hip_pitch"] == pytest.approx((-np.pi, np.radians(dk.JOINT_TRAVEL_DEG["left_hip_pitch"][1] - 3.0)))
    assert clip[dk.HEAD_ROLL_JOINT] == pytest.approx((-limit_15(), limit_15()))
    import re

    for name, (lo, hi) in clip.items():
        home = next(v for p, v in mc.HOME_FRAME.joint_pos.items() if re.fullmatch(p, name))
        assert lo < home < hi, name


def test_head_roll_limit_reverts_at_none(monkeypatch):
    monkeypatch.setattr(dk, "HEAD_ROLL_LIMIT_DEG", None)
    cad = mc.get_walk_spec().compile()
    model = dk.limit_head_roll(mc.get_walk_spec()).compile()
    np.testing.assert_array_equal(model.jnt_range, cad.jnt_range)
    assert dk.head_roll_limit_rad() is None


def test_head_roll_limit_only_narrows():
    cad = mc.get_walk_spec().compile()
    model = dk.limit_head_roll(mc.get_walk_spec(), limit_deg=40.0).compile()
    np.testing.assert_array_equal(model.jnt_range, cad.jnt_range)


def _colliding_bodies(model):
    import mujoco

    return {
        mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, model.geom_bodyid[g])
        for g in range(model.ngeom)
        if model.geom_contype[g] or model.geom_conaffinity[g]
    }


@pytest.mark.parametrize("spec_fn", [dk.get_dukki_standup_spec, dk.get_dukki_backlash_spec])
def test_ground_contact_models_collide_the_whole_body(spec_fn, monkeypatch):
    """The thighs, brackets and feet collide on the stand-up models, and not with DUKKI_BODY_CONTACT=0."""
    import mujoco

    from mjlab_microduck.tasks.dukki import home_rad

    monkeypatch.delenv("DUKKI_BODY_CONTACT", raising=False)
    model = spec_fn().compile()
    added = {"upper_leg_left", "upper_leg_right", "yaw2roll", "bearing_roll", "neck", "neck_pitch", "yaw_roll_motion"}
    assert added <= _colliding_bodies(model)
    # standing at HOME, in the air: no part touches another
    data = mujoco.MjData(model)
    data.qpos[2], data.qpos[3] = 0.5, 1.0
    for j in range(model.njnt):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j)
        if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE and not name.startswith("passive"):
            data.qpos[model.jnt_qposadr[j]] = home_rad(name)
    mujoco.mj_forward(model, data)
    assert data.ncon == 0
    monkeypatch.setenv("DUKKI_BODY_CONTACT", "0")
    assert not added & _colliding_bodies(spec_fn().compile())


def _bench_env(**kw):
    from mjlab.envs import ManagerBasedRlEnv

    from mjlab_microduck.tasks.j288_testbench_env_cfg import make_j288_testbench_env_cfg

    cfg = make_j288_testbench_env_cfg(play=True, **kw)
    cfg.scene.num_envs = 2
    for group in cfg.observations.values():
        group.enable_corruption = False
    env = ManagerBasedRlEnv(cfg=cfg, device="cpu")
    env.reset(seed=0)
    return env


@pytest.fixture(scope="module")
def bench_env():
    env = _bench_env()
    yield env
    env.close()


def test_bench_uses_j288_m6(bench_env):
    from mjlab_microduck.actuator import J288DRActuator

    act = bench_env.scene["robot"].actuators[0]
    assert isinstance(act, J288DRActuator)
    assert torch.allclose(act.kp, torch.full_like(act.kp, dk.J288_KP))
    assert torch.allclose(act.kd, torch.full_like(act.kd, dk.J288_KD))
    assert bench_env.sim.mj_model.dof_armature[0] == pytest.approx(6.27e-4, rel=1e-2)


def test_friction_scale_applied_once(bench_env):
    """BAM applies friction_scale itself; the mixin must not apply it again."""
    act = bench_env.scene["robot"].actuators[0]
    motor = torch.full((2, 1), 0.3)
    external = torch.full((2, 1), 0.1)
    stribeck = torch.zeros((2, 1))
    act.reset_friction_scale(slice(None))
    base = act._compute_friction_budget(motor, external, stribeck)
    act.set_friction_scale(slice(None), torch.full((2, 1), 2.0))
    scaled = act._compute_friction_budget(motor, external, stribeck)
    act.reset_friction_scale(slice(None))
    assert torch.allclose(scaled, 2.0 * base)


def test_position_difference_velocity(bench_env):
    env = bench_env
    robot = env.scene["robot"]
    q_prev = robot.data.joint_pos[:, 0].clone()
    for _ in range(3):
        obs, *_ = env.step(torch.tensor([[0.5], [-0.5]]))
        q = robot.data.joint_pos[:, 0].clone()
        expected = (q - q_prev) / env.step_dt
        assert torch.allclose(obs["actor"][:, 1], expected, atol=1e-5)
        # Recomputing within the same step does not change it.
        again = env.observation_manager.compute()["actor"][:, 1]
        assert torch.allclose(again, expected, atol=1e-5)
        q_prev = q
    env.reset(env_ids=torch.tensor([0]))
    vel = env.observation_manager.compute()["actor"][:, 1]
    assert vel[0] == 0.0 and vel[1] != 0.0


def test_per_joint_gains_and_reset():
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.entity import EntityArticulationInfoCfg

    from mjlab_microduck.robot.j288_testbench_constants import TESTBENCH_JOINT
    from mjlab_microduck.tasks.j288_testbench_env_cfg import make_j288_testbench_env_cfg

    cfg = make_j288_testbench_env_cfg(play=True)
    robot = cfg.scene.entities["robot"]
    act_cfg = dk.make_j288_actuators(
        target_names_expr=(TESTBENCH_JOINT,),
        joint_gains=((TESTBENCH_JOINT, 3.0, 0.07),),
        delay_min_lag=0,
        delay_max_lag=0,
    )
    robot.articulation = EntityArticulationInfoCfg(
        actuators=(act_cfg,), soft_joint_pos_limit_factor=1.0
    )
    cfg.scene.num_envs = 2
    env = ManagerBasedRlEnv(cfg=cfg, device="cpu")
    env.reset(seed=0)
    act = env.scene["robot"].actuators[0]
    assert torch.allclose(act.kp, torch.full_like(act.kp, 3.0))
    assert torch.allclose(act.kd, torch.full_like(act.kd, 0.07))
    act.set_joint_gains(torch.tensor([1]), kp=0.5)
    env.reset(env_ids=torch.tensor([1]))
    assert act.kp[1, 0] == pytest.approx(3.0)
    env.close()


def test_dukki_tasks_registered_with_microduck_obs_layout():
    from mjlab.tasks.registry import load_env_cfg

    from mjlab_microduck.tasks.dukki import joint_vel_position_difference

    for dukki_id, base_id in [
        ("Mjlab-Velocity-Flat-Dukki", "Mjlab-Velocity-Flat-MicroDuck"),
        ("Mjlab-Velocity-Flat-Backlash-Dukki", "Mjlab-Velocity-Flat-Backlash-MicroDuck"),
        ("Mjlab-VelStand-Flat-Dukki", "Mjlab-VelStand-Flat-MicroDuck"),
        ("Mjlab-StandUp-Flat-Dukki", "Mjlab-StandUp-Flat-MicroDuck"),
        ("Mjlab-SitStand-Flat-Dukki", "Mjlab-SitStand-Flat-MicroDuck"),
    ]:
        d, b = load_env_cfg(dukki_id), load_env_cfg(base_id)
        assert list(d.observations["actor"].terms) == list(b.observations["actor"].terms)
        jv = d.observations["actor"].terms["joint_vel"]
        assert jv.func is joint_vel_position_difference
        assert jv.delay_max_lag == 0
        acts = d.scene.entities["robot"].articulation.actuators
        assert type(acts[0]).__name__ == "J288DRActuatorCfg"
    # The J288 backlash twin keeps rotor-side joint obs (no encoder-through-backlash).
    d = load_env_cfg("Mjlab-Velocity-Flat-Backlash-Dukki")
    assert d.observations["actor"].terms["joint_pos"].func.__name__ == "joint_pos_rel"
    assert d.observations["critic"].terms["joint_vel"].func.__name__ == "joint_vel_rel"


def test_dukki_tasks_penalise_commands_past_the_stop():
    """The first Dukki runs jammed a hip_yaw against its stop at the torque clamp."""
    from mjlab.tasks.registry import load_env_cfg

    from mjlab_microduck.tasks.dukki import OVER_LIMIT_TORQUE, make_dukki_variant
    from mjlab_microduck.tasks.microduck_velocity_env_cfg import make_microduck_velocity_env_cfg

    for task in ("Mjlab-Velocity-Flat-Dukki", "Mjlab-Velocity-Flat-Backlash-Dukki"):
        term = load_env_cfg(task).rewards["action_over_limit"]
        assert term.weight < 0
        assert term.params["overshoot"] == pytest.approx(OVER_LIMIT_TORQUE / dk.J288_KP)
    # The allowance follows the gains, so a gain sweep keeps the same torque cap.
    cfg = make_dukki_variant(make_microduck_velocity_env_cfg(), kp=4.0)
    assert cfg.rewards["action_over_limit"].params["overshoot"] == pytest.approx(OVER_LIMIT_TORQUE / 4.0)


def test_onnx_expert_matches_onnxruntime():
    """The stand expert rebuilt from Pollen's ONNX must give the exported policy's actions."""
    import pathlib

    import numpy as np
    import pytest
    from tensordict import TensorDict

    path = pathlib.Path("logs/hf/microduck-policies/alpha_stand.onnx")
    if not path.exists():
        pytest.skip("alpha_stand.onnx not downloaded")
    import onnxruntime as ort

    from mjlab_microduck.tasks.distill import OnnxActorExpert

    expert = OnnxActorExpert(path, ["actor"])
    session = ort.InferenceSession(str(path))
    rng = np.random.default_rng(0)
    for _ in range(5):
        x = rng.normal(size=(1, 61)).astype(np.float32)
        want = session.run(None, {"obs": x})[0]
        got = expert(TensorDict({"actor": torch.from_numpy(x)}, batch_size=[1])).numpy()
        assert np.allclose(got, want, atol=1e-5)


def test_dukki_sitstand_keeps_head_off_ground():
    from mjlab.tasks.registry import load_env_cfg

    from mjlab_microduck.tasks import dukki

    cfg = load_env_cfg("Mjlab-SitStand-Flat-Dukki")
    sensor = next(s for s in cfg.scene.sensors if s.name == dukki.HEAD_GROUND_SENSOR)
    assert sensor.primary.mode == "subtree" and sensor.primary.pattern == "neck"
    assert cfg.rewards["head_ground_contact"].weight == dukki.HEAD_GROUND_CONTACT_WEIGHT < 0
    assert cfg.rewards["head_ground_force"].weight == dukki.HEAD_GROUND_FORCE_WEIGHT < 0
    assert "sample_still" in cfg.events  # still practice kept
    assert cfg.rewards["sit_stall"].func is dukki.SitStall and cfg.rewards["sit_stall"].weight < 0
    assert cfg.rewards["stand_stall"].params["posture"] == "stand" and cfg.rewards["stand_stall"].weight < 0
    assert cfg.rewards["rise_speed_squared"].weight == dukki.SOFT_TRANSITION_WEIGHT < 0
    assert cfg.rewards["descent_speed_squared"].weight == dukki.SOFT_TRANSITION_WEIGHT
    # Pollen's microduck sit-stand is unchanged.
    base = load_env_cfg("Mjlab-SitStand-Flat-MicroDuck")
    assert "head_ground_contact" not in base.rewards and "sit_stall" not in base.rewards
    assert all(s.name != dukki.HEAD_GROUND_SENSOR for s in base.scene.sensors)


def test_sit_stall_counts_from_the_sit_command():
    from types import SimpleNamespace

    from mjlab_microduck.tasks import dukki

    n, dt = 3, 0.02
    cmd = torch.zeros(n, 3)
    z = torch.tensor([0.115, 0.115, 0.062])
    env = SimpleNamespace(
        num_envs=n,
        device="cpu",
        step_dt=dt,
        command_manager=SimpleNamespace(get_term=lambda name: SimpleNamespace(vel_command_b=cmd)),
        scene={"robot": SimpleNamespace(data=SimpleNamespace(root_link_pos_w=torch.stack([torch.zeros(n), torch.zeros(n), z], 1)))},
    )
    term = dukki.SitStall(None, env)
    cmd[:2, 0] = 1.0  # robots 0 and 1 told to sit, robot 2 seated and told to sit too
    cmd[2, 0] = 1.0
    steps = int(dukki.SIT_STALL_GRACE_S / dt)
    for _ in range(steps):
        assert term(env).sum() == 0  # within the grace period
    term(env)  # age reaches the grace period exactly; the cost starts past it
    out = term(env)
    assert out.tolist() == [1.0, 1.0, 0.0]  # still standing after it; the seated one is fine
    cmd[1, 0] = 0.0  # robot 1 told to stand: no cost
    assert term(env).tolist() == [1.0, 0.0, 0.0]
    cmd[1, 0] = 1.0  # sit again: the grace period starts over
    assert term(env).tolist() == [1.0, 0.0, 0.0]


def test_sit_still_feet(monkeypatch):
    from types import SimpleNamespace

    from mjlab.tasks.registry import load_env_cfg

    from mjlab_microduck.tasks import dukki

    monkeypatch.delenv("DUKKI_SIT_STILL_FEET", raising=False)
    assert dukki.dukki_sit_still_feet() is None
    monkeypatch.setenv("DUKKI_SIT_STILL_FEET", "-100,-2")
    assert dukki.dukki_sit_still_feet() == (-100.0, -2.0)
    cfg = dukki.make_soft_transitions(load_env_cfg("Mjlab-SitStand-Flat-Dukki"))
    assert cfg.rewards["feet_speed_squared"].weight == -100.0
    # The soles only: the manager resolves an asset_cfg given in params, never a default argument.
    assert cfg.rewards["feet_speed_squared"].params["asset_cfg"].site_names == dukki.FOOT_SITES
    assert cfg.rewards["trunk_yaw_rate_squared"].weight == -2.0
    for bad in ("100,-2", "-1", "-1,-2,-3"):
        monkeypatch.setenv("DUKKI_SIT_STILL_FEET", bad)
        with pytest.raises(ValueError):
            dukki.dukki_sit_still_feet()

    v = torch.tensor([[[0.1, 0.0, 0.0], [0.0, 0.2, 0.3]], [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]])
    w = torch.tensor([[0.5, 0.5, 2.0], [0.0, 0.0, -1.0]])
    env = SimpleNamespace(scene={"robot": SimpleNamespace(data=SimpleNamespace(site_lin_vel_w=v, root_link_ang_vel_b=w))})
    asset = SimpleNamespace(name="robot", site_ids=[0, 1])
    assert dukki.feet_speed_squared(env, asset).tolist() == pytest.approx([0.01 + 0.04 + 0.09, 0.0])
    assert dukki.trunk_yaw_rate_squared(env).tolist() == pytest.approx([4.0, 1.0])


def test_stand_stall_and_vertical_speed_squared():
    from types import SimpleNamespace

    from mjlab_microduck.tasks import dukki

    n, dt = 2, 0.02
    cmd = torch.zeros(n, 3)  # both told to stand
    z = torch.tensor([0.062, 0.115])  # robot 0 still seated, robot 1 standing
    vz = torch.tensor([0.5, -0.3])
    data = SimpleNamespace(
        root_link_pos_w=torch.stack([torch.zeros(n), torch.zeros(n), z], 1),
        root_link_lin_vel_w=torch.stack([torch.zeros(n), torch.zeros(n), vz], 1),
    )
    env = SimpleNamespace(
        num_envs=n,
        device="cpu",
        step_dt=dt,
        command_manager=SimpleNamespace(get_term=lambda name: SimpleNamespace(vel_command_b=cmd)),
        scene={"robot": SimpleNamespace(data=data)},
    )
    term = dukki.SitStall(None, env)
    for _ in range(int(dukki.SIT_STALL_GRACE_S / dt) + 2):
        out = term(env, posture="stand")
    assert out.tolist() == [1.0, 0.0]
    rise = dukki.rise_speed_squared(env)
    assert rise[0] == pytest.approx((0.5 - dukki.SOFT_RISE_MAX_VZ) ** 2)
    assert rise[1] == 0.0
    drop = dukki.descent_speed_squared(env)
    assert drop[0] == 0.0
    assert drop[1] == pytest.approx((0.3 - dukki.SOFT_DESCENT_MAX_VZ) ** 2)


def test_dukki_standup_distill_has_soft_upright_rise():
    from mjlab.tasks.registry import load_env_cfg

    from mjlab_microduck.tasks import dukki

    cfg = load_env_cfg("Mjlab-StandUp-Flat-Dukki-Distill")
    term = cfg.rewards["vertical_speed_squared_upright"]
    assert term.func is dukki.vertical_speed_squared_upright and term.weight < 0
    assert "vertical_speed_squared_upright" not in load_env_cfg("Mjlab-StandUp-Flat-MicroDuck").rewards


def test_vertical_speed_squared_upright_gated_by_tilt():
    import math
    from types import SimpleNamespace

    from mjlab_microduck.tasks import dukki

    tilt = math.radians(40.0)
    g = torch.tensor([[0.0, 0.0, -1.0], [math.sin(tilt), 0.0, -math.cos(tilt)], [0.0, 0.0, -1.0]])
    vz = torch.tensor([0.5, 0.5, -0.4])
    data = SimpleNamespace(projected_gravity_b=g, root_link_lin_vel_w=torch.stack([torch.zeros(3), torch.zeros(3), vz], 1))
    env = SimpleNamespace(scene={"robot": SimpleNamespace(data=data)})
    out = dukki.vertical_speed_squared_upright(env)
    assert out[0] == pytest.approx((0.5 - dukki.SOFT_RISE_MAX_VZ) ** 2)
    assert out[1] == 0.0  # tilted past the gate: the expert's part, left alone
    assert out[2] == pytest.approx((0.4 - dukki.SOFT_DESCENT_MAX_VZ) ** 2)


HEAD_POSE_TASKS = [
    "Mjlab-Velocity-Flat-Dukki",
    "Mjlab-SitStand-Flat-Dukki",
    "Mjlab-StandUp-Flat-Dukki",
    "Mjlab-StandUp-Flat-Dukki-Distill",
]


@pytest.mark.parametrize("task", HEAD_POSE_TASKS)
def test_dukki_head_pose_commands_within_the_stops(task):
    """Head pose command and curriculum never ask a head joint past 90% of what it can reach
    from HOME inside its target clip; every joint target is clipped as the robot clips it."""
    from mjlab.tasks.registry import load_env_cfg

    from mjlab_microduck.tasks import dukki

    base = load_env_cfg(task.replace("-Dukki", "-MicroDuck").replace("-Distill", ""))
    cfg = load_env_cfg(task)
    clip = dk.target_clip_rad()
    caps = dukki.head_pose_caps(clip)

    def capped(ranges):
        return [(max(lo, c_lo), min(hi, c_hi)) for (lo, hi), (c_lo, c_hi) in zip(ranges, caps, strict=True)]

    cmd, base_cmd = cfg.commands["head_pose"].ranges, base.commands["head_pose"].ranges
    np.testing.assert_allclose(np.array(cmd), np.array(capped(base_cmd)), atol=1e-12)
    stages = cfg.curriculum["head_pose_range"].params["range_stages"]
    base_stages = base.curriculum["head_pose_range"].params["range_stages"]
    for stage, base_stage in zip(stages, base_stages, strict=True):
        np.testing.assert_allclose(np.array(stage["ranges"]), np.array(capped(base_stage["ranges"])), atol=1e-12)
        assert stage["step"] == base_stage["step"]
    i = dukki.HEAD_ROLL_COMMAND_INDEX
    roll_cap = dukki.HEAD_ROLL_COMMAND_SHARE * np.radians(dk.HEAD_ROLL_LIMIT_DEG)
    assert stages[-1]["ranges"][i] == pytest.approx((-roll_cap, roll_cap))
    assert base_stages[-1]["ranges"][i][1] > roll_cap  # the base task keeps its own (wider) range
    # The neck can pitch only about 17 degrees above HOME before its stop (about 12 before the neck
    # was modified to tilt further back, 28/11/2026).
    neck = dukki.HEAD_POSE_JOINTS.index("neck_pitch")
    neck_cap = dukki.HEAD_ROLL_COMMAND_SHARE * (clip["neck_pitch"][1] - dukki.home_rad("neck_pitch"))
    assert stages[-1]["ranges"][neck][1] == pytest.approx(neck_cap)
    assert neck_cap < np.radians(17.0)
    assert cfg.actions["joint_pos"].clip == {k: pytest.approx(v) for k, v in clip.items()}
    assert base.actions["joint_pos"].clip is None


def test_head_roll_target_clipped_in_the_env():
    """A head_roll action far past the stop reaches the actuator as the limit; other joints untouched."""
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.tasks.registry import load_env_cfg

    cfg = load_env_cfg("Mjlab-Velocity-Flat-Dukki", play=True)
    cfg.scene.num_envs = 2
    env = ManagerBasedRlEnv(cfg=cfg, device="cpu")
    try:
        term = env.action_manager.get_term("joint_pos")
        k = term.target_names.index(dk.HEAD_ROLL_JOINT)
        raw = torch.zeros(2, term.action_dim)
        raw[0, k], raw[1, k] = 100.0, -100.0
        term.process_actions(raw)
        limit = np.radians(dk.HEAD_ROLL_LIMIT_DEG)
        assert term._processed_actions[:, k].tolist() == pytest.approx([limit, -limit])
        others = [j for j in range(term.action_dim) if j != k]
        torch.testing.assert_close(term._processed_actions[:, others], (raw * term._scale + term._offset)[:, others])
    finally:
        env.close()


def test_dukki_tasks_randomise_friction_per_joint():
    """Every Dukki task that randomises BAM friction does it per joint, 1 to 3 times the bench fit."""
    from mjlab.tasks.registry import load_env_cfg

    from mjlab_microduck.tasks import dukki

    for task in HEAD_POSE_TASKS:
        terms = [t for t in load_env_cfg(task).events.values()
                 if t is not None and t.func is dukki.randomize_bam_friction_per_joint]
        assert terms, task
        assert all(t.params["scale_range"] == dukki.DUKKI_FRICTION_SCALE_RANGE for t in terms), task


def test_friction_model_draw(monkeypatch):
    """DUKKI_FRICTION_MODEL: a level the robot's joints share, each joint's own factor, and in a share of the
    episodes one or two leg joints multiplied again. Unset, the even draw over the range is unchanged."""
    from types import SimpleNamespace

    from mjlab_microduck.actuator.friction_dr_bam import FrictionDRMixin
    from mjlab_microduck.tasks import dukki

    names = [f"{side}_{j}" for side in ("left", "right") for j in ("hip_yaw", "hip_roll", "hip_pitch", "knee", "ankle")]
    names = names[:5] + ["neck_pitch", "head_pitch", "head_yaw", "head_roll"] + names[5:]
    n = 20000

    class Fake(FrictionDRMixin):
        def __init__(self):
            self._dof_ids = list(range(len(names)))
            self.target_names = [f"robot/{name}" for name in names]
            self.friction_scale = torch.ones(n, 1)

    def draw(model):
        act = Fake()
        env = SimpleNamespace(num_envs=n, device="cpu", scene={"robot": SimpleNamespace(actuators=[act])})
        torch.manual_seed(0)
        dukki.randomize_bam_friction_per_joint(env, None, (0.8, 4.0), model=model)
        return act.friction_scale

    even = draw(None)
    assert even.shape == (n, len(names)) and float(even.min()) >= 0.8 and float(even.max()) <= 4.0

    legs = [j for j, name in enumerate(names) if "neck" not in name and "head" not in name]
    head = [j for j in range(len(names)) if j not in legs]
    plain = draw((0.6, 1.4, 0.7, 1.4, 0.0, 1.5, 2.5))
    assert float(plain.min()) >= 0.6 * 0.7 - 1e-6 and float(plain.max()) <= 1.4 * 1.4 + 1e-6
    # The shared level shows as joints of one robot moving together.
    assert float(torch.corrcoef(plain[:, [0, 12]].T)[0, 1]) > 0.3

    sticky = draw((0.6, 1.4, 0.7, 1.4, 0.25, 1.5, 2.5))
    assert float(sticky[:, head].max()) <= 1.4 * 1.4 + 1e-6          # never a head joint
    assert float(sticky.max()) <= 1.4 * 1.4 * 2.5 + 1e-6
    over = (sticky[:, legs] > 1.4 * 1.4 + 1e-6).sum(dim=1)           # joints only a sticky factor can reach
    assert int(over.max()) <= 2
    # Same seed, so the same level and joint factors: the ratio is the sticky factor alone.
    ratio = sticky / plain
    touched = (ratio > 1.0 + 1e-6).sum(dim=1)
    assert int(touched.max()) == 2 and float(ratio.max()) <= 2.5 + 1e-5 and float(ratio[ratio > 1.0 + 1e-6].min()) >= 1.5 - 1e-5
    assert abs(float((touched > 0).float().mean()) - 0.25) < 0.02
    assert abs(float((touched == 2).float().mean()) - 0.125) < 0.02

    monkeypatch.setenv("DUKKI_FRICTION_MODEL", "0.6,1.4,0.7,1.4,0.25,1.5,2.5")
    assert dukki.dukki_friction_model() == (0.6, 1.4, 0.7, 1.4, 0.25, 1.5, 2.5)
    monkeypatch.setenv("DUKKI_FRICTION_MODEL", "0.6,1.4,0.7")
    with pytest.raises(ValueError):
        dukki.dukki_friction_model()
    monkeypatch.delenv("DUKKI_FRICTION_MODEL")
    assert dukki.dukki_friction_model() is None


def test_friction_scale_is_per_joint_in_the_env():
    """After a reset each joint has its own friction scale, inside the range."""
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.tasks.registry import load_env_cfg

    from mjlab_microduck.actuator.friction_dr_bam import FrictionDRMixin

    cfg = load_env_cfg("Mjlab-Velocity-Flat-Dukki", play=True)
    cfg.scene.num_envs = 4
    env = ManagerBasedRlEnv(cfg=cfg, device="cpu")
    try:
        env.reset()
        acts = [a for a in env.scene["robot"].actuators if isinstance(a, FrictionDRMixin)]
        assert acts
        for a in acts:
            scale = a.friction_scale
            assert scale.shape == (4, len(a._dof_ids))
            assert float(scale.min()) >= 1.0 and float(scale.max()) <= 3.0
            assert float(scale.std(dim=1).min()) > 0.0  # joints differ within an env
    finally:
        env.close()


def test_dukki_tasks_train_unfiltered_but_can_low_pass():
    """Dukki tasks train with the plain action (Pollen's recipe: filter only on the robot);
    use_legs_lowpass still builds robotd's leg filter when asked."""
    import re

    from mjlab.envs.mdp.actions import JointPositionActionCfg
    from mjlab.tasks.registry import load_env_cfg

    from mjlab_microduck.tasks import dukki
    from mjlab_microduck.tasks.lowpass_action import LowPassJointPositionActionCfg

    assert dukki.DUKKI_LEGS_LOWPASS == 1.0
    for task in HEAD_POSE_TASKS:
        action = load_env_cfg(task).actions["joint_pos"]
        assert type(action) is JointPositionActionCfg, task
    cfg = dukki.use_legs_lowpass(load_env_cfg("Mjlab-Velocity-Flat-Dukki"), 0.7)
    action = cfg.actions["joint_pos"]
    assert isinstance(action, LowPassJointPositionActionCfg)
    assert action.lowpass == {dukki.LEG_JOINTS: 0.7}
    for name in ("left_knee", "right_hip_roll", "left_ankle", "right_hip_yaw"):
        assert re.fullmatch(dukki.LEG_JOINTS, name)
    for name in ("neck_pitch", "head_pitch", "head_yaw", "head_roll"):
        assert not re.fullmatch(dukki.LEG_JOINTS, name)


def test_dukki_tasks_widen_encoder_bias_and_randomise_kp():
    """Encoder offsets in ±2 degrees and a per-joint kp scale event, on every Dukki task."""
    from mjlab.tasks.registry import load_env_cfg

    from mjlab_microduck.tasks import dukki

    for task in HEAD_POSE_TASKS:
        cfg = load_env_cfg(task)
        assert cfg.events["encoder_bias"].params["bias_range"] == dukki.DUKKI_ENCODER_BIAS_RANGE, task
        term = cfg.events["randomize_j288_kp"]
        assert term.func is dukki.randomize_j288_kp_per_joint and term.params["scale_range"] == dukki.DUKKI_KP_SCALE_RANGE


def test_calibration_spread_can_be_turned_off(monkeypatch):
    """DUKKI_CALIBRATION_SPREAD=0 leaves the base task's encoder offsets and adds no kp event."""
    from mjlab_microduck.tasks import dukki
    from mjlab_microduck.tasks.microduck_velocity_env_cfg import ENCODER_BIAS_RANGE, make_microduck_velocity_env_cfg

    monkeypatch.setenv("DUKKI_CALIBRATION_SPREAD", "0")
    assert not dukki.dukki_calibration_spread()
    cfg = dukki.use_dukki_calibration_spread(make_microduck_velocity_env_cfg())
    assert cfg.events["encoder_bias"].params["bias_range"] == ENCODER_BIAS_RANGE
    assert "randomize_j288_kp" not in cfg.events
    monkeypatch.setenv("DUKKI_CALIBRATION_SPREAD", "1")
    cfg = dukki.use_dukki_calibration_spread(make_microduck_velocity_env_cfg())
    assert cfg.events["encoder_bias"].params["bias_range"] == dukki.DUKKI_ENCODER_BIAS_RANGE
    assert "randomize_j288_kp" in cfg.events

def test_kp_is_scaled_per_joint_in_the_env():
    """After a reset each joint's kp is its default times its own factor in 0.85 to 1.15."""
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.tasks.registry import load_env_cfg

    from mjlab_microduck.actuator import J288DRActuator

    cfg = load_env_cfg("Mjlab-Velocity-Flat-Dukki", play=True)
    cfg.scene.num_envs = 4
    env = ManagerBasedRlEnv(cfg=cfg, device="cpu")
    try:
        env.reset()
        acts = [a for a in env.scene["robot"].actuators if isinstance(a, J288DRActuator)]
        assert acts
        for a in acts:
            ratio = a.kp / a.default_kp
            assert float(ratio.min()) >= 0.85 - 1e-6 and float(ratio.max()) <= 1.15 + 1e-6
            assert float(ratio.std(dim=1).min()) > 0.0
    finally:
        env.close()

def test_critic_physics_leaves_the_actor_alone():
    """DUKKI_CRITIC_PHYSICS gives the critic each joint's friction scale and kd and the ground's softness;
    the actor keeps its 61 inputs."""
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.tasks.registry import load_env_cfg

    from mjlab_microduck.tasks import dukki

    task = "Mjlab-Velocity-Flat-Backlash-Dukki"
    plain = load_env_cfg(task, play=True)
    cfg = dukki.use_critic_physics(load_env_cfg(task, play=True), enabled=True)
    assert list(cfg.observations["actor"].terms) == list(plain.observations["actor"].terms)
    assert list(cfg.observations["critic"].terms) == [*plain.observations["critic"].terms, "physics"] or "physics" in plain.observations["critic"].terms
    assert dukki.use_critic_physics(load_env_cfg(task, play=True), enabled=False).observations["critic"].terms.keys() == plain.observations["critic"].terms.keys()
    cfg.scene.num_envs = 4
    env = ManagerBasedRlEnv(cfg=cfg, device="cpu")
    try:
        joints = sum(len(a._dof_ids) for a in env.scene["robot"].actuators)
        width = 2 * joints + 1
        assert dukki.critic_physics(env).shape == (4, width)  # same width before the first reset
        obs, _ = env.reset()
        assert obs["actor"].shape == (4, 61)
        physics = dukki.critic_physics(env)
        assert physics.shape == (4, width)
        assert torch.equal(obs["critic"][:, -width:], physics)
        lo, hi = dukki.dukki_friction_range()
        friction, kd10, soft = physics[:, :joints], physics[:, joints:2 * joints], physics[:, -1]
        assert float(friction.min()) >= lo - 1e-6 and float(friction.max()) <= hi + 1e-6
        assert float(friction.std(dim=1).min()) > 0.0  # a scale per joint
        assert 0.1 < float(kd10.min()) and float(kd10.max()) < 2.0
        assert float(soft.abs().max()) == 0.0  # soft ground off
    finally:
        env.close()
