"""The two optional costs against hopping from foot to foot (tasks/dukki.py, module docstring 20)."""

from __future__ import annotations

import pytest
import torch

import mjlab_microduck.tasks  # noqa: F401  (tasks first, as in test_dukki.py)
from mjlab_microduck.tasks import dukki

WALK = "Mjlab-Velocity-Flat-Backlash-Dukki"
STAND = "Mjlab-StandUp-Flat-Backlash-Dukki"


def test_no_hop_switches_are_off_by_default_and_refuse_a_reward(monkeypatch):
    for name, read in (("DUKKI_NO_FLIGHT", dukki.dukki_no_flight), ("DUKKI_PLANTED_FOOT", dukki.dukki_planted_foot)):
        monkeypatch.delenv(name, raising=False)
        assert read() is None
        monkeypatch.setenv(name, "-20")
        assert read() == -20.0
        monkeypatch.setenv(name, "5")
        with pytest.raises(ValueError):
            read()
        monkeypatch.delenv(name)


def test_no_hop_costs_join_the_walk_tasks_only(monkeypatch):
    from mjlab.tasks.registry import load_env_cfg

    monkeypatch.delenv("DUKKI_NO_FLIGHT", raising=False)
    monkeypatch.delenv("DUKKI_PLANTED_FOOT", raising=False)
    plain = load_env_cfg(WALK, play=True)
    assert "no_sole_down" not in plain.rewards and "lower_sole_speed" not in plain.rewards
    assert dukki.use_planted_foot(dukki.use_no_flight(load_env_cfg(WALK, play=True))).rewards.keys() == plain.rewards.keys()

    cfg = dukki.use_planted_foot(dukki.use_no_flight(load_env_cfg(WALK, play=True), weight=-20.0), weight=-5.0)
    assert cfg.rewards["no_sole_down"].weight == -20.0
    assert cfg.rewards["lower_sole_speed"].weight == -5.0

    stand = load_env_cfg(STAND, play=True)
    before = set(stand.rewards)
    assert set(dukki.use_planted_foot(dukki.use_no_flight(stand, weight=-20.0), weight=-5.0).rewards) == before


def test_no_hop_costs_read_a_standing_robot_as_planted():
    """A robot standing on both feet has a sole down and a lower sole that is all but still."""
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.managers.scene_entity_config import SceneEntityCfg
    from mjlab.tasks.registry import load_env_cfg

    cfg = dukki.use_planted_foot(dukki.use_no_flight(load_env_cfg(WALK, play=True), weight=-20.0), weight=-5.0)
    cfg.scene.num_envs = 4
    env = ManagerBasedRlEnv(cfg=cfg, device="cpu")
    try:
        env.reset()
        for _ in range(25):
            env.step(torch.zeros(4, env.action_manager.total_action_dim))
        feet = SceneEntityCfg("robot", site_names=("left_foot", "right_foot"))
        feet.resolve(env.scene)
        flight = dukki.no_sole_down(env)
        speed = dukki.lower_sole_speed(env, feet)
        assert flight.shape == (4,) and speed.shape == (4,)
        assert float(flight.sum()) == 0.0
        assert torch.isfinite(speed).all() and float(speed.max()) < 0.2
        assert float(dukki.no_sole_down(env, sensor_name="no_such_sensor").sum()) == 0.0
    finally:
        env.close()
