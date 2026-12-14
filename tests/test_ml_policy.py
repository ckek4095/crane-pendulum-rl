"""Тесты задачи 6, часть 3: обученная сеть как регулятор (PolicyController)."""
import dataclasses
import json

import numpy as np
import pytest

from ml.config import EnvConfig
from ml.evaluate import run_episode
from ml.policy import PolicyController
from ml.scenarios import Scenario
from ml.train_ppo import train


@pytest.fixture(scope='module')
def trained(tmp_path_factory):
    """Одна крошечная модель на все тесты файла (1 цикл обучения, ~2 с), обучена на Эйлере."""
    cfg = EnvConfig(integrator='euler', sim_dt=0.05)
    out = train(cfg, seed=0, timesteps=2048, out_dir=tmp_path_factory.mktemp('model'), n_envs=1)
    return out, cfg


def test_config_round_trip_through_json():
    cfg = EnvConfig(reward_weights=(2.0, 0.1, 0.5, 0.1, 1.0, 0.5), force_delay=0.1)
    d = json.loads(json.dumps(dataclasses.asdict(cfg)))
    assert EnvConfig.from_dict(d) == cfg


def test_cfg_is_read_from_meta(trained):
    out, cfg = trained
    assert PolicyController(out).cfg == cfg            # нормировка — та же, что при обучении


def test_cfg_can_be_overridden(trained):
    out, _ = trained
    test_cfg = EnvConfig(force_delay=0.1)              # испытание «ошибка модели»
    assert PolicyController(out, cfg=test_cfg).cfg == test_cfg


def test_act_respects_limits(trained):
    out, _ = trained
    pc = PolicyController(out)
    cfg = pc.cfg
    for obs in (np.array([-20, 0, 3, 0, 0.05, 0]), np.array([1e3, -50, 1e3, 9, 3, -30]), np.zeros(6)):
        a = pc.act(obs)
        assert a.shape == (2,)
        assert abs(a[0]) <= cfg.f_max and abs(a[1]) <= cfg.hoist_acc_max


def test_act_is_deterministic(trained):
    out, _ = trained
    pc = PolicyController(out)
    obs = np.array([-20, 0.5, 3, 0, 0.05, -0.02])
    np.testing.assert_array_equal(pc.act(obs), pc.act(obs))


def test_runs_through_evaluation(trained):
    out, _ = trained
    pc = PolicyController(out)
    r = run_episode(pc, Scenario(1e4, 20.0, 10.0, 10.0, None), EnvConfig(episode_time=2.0))
    assert r.obs.shape == (41, 6) and np.isfinite(r.episode_return)
