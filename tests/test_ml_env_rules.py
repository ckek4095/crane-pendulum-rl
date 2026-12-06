"""Тесты задачи 4: награда, нарушения, конец эпизода, запаздывание привода, Эйлер."""
import numpy as np
import pytest

import ml.env as envmod
from ml.config import EnvConfig
from ml.env import CraneEnv, reward
from ml.scenarios import Scenario

REST = Scenario(mass=1e4, x_target=0.0, l0=10.0, l_target=10.0, gust=None)


# ---------------------------------------------------------------- награда

def test_reward_zero_at_target():
    assert reward(np.zeros(6), np.zeros(2), EnvConfig()) == 0


def test_reward_formula():
    cfg = EnvConfig()
    obs, a = np.array([1.0, 0, 0, 0, 2.0, 0]), np.array([0.5, 0.0])
    expected = -cfg.control_dt * (1.0 * 1 + 1.0 * 4 + cfg.action_weight * 0.25)
    assert reward(obs, a, cfg) == pytest.approx(expected)


def test_reward_abs_term():
    cfg = EnvConfig(reward_abs_weights=(0.5, 0, 0.2, 0, 0, 0))
    obs, a = np.array([-0.2, 0, 0.1, 0, 0, 0]), np.zeros(2)
    expected = -cfg.control_dt * (1.0 * 0.04 + 0.5 * 0.01      # квадратичная часть, как раньше
                                  + 0.5 * 0.2 + 0.2 * 0.1)      # новая часть: веса × |obs|
    assert reward(obs, a, cfg) == pytest.approx(expected)


def test_reward_abs_term_is_off_by_default():
    obs = np.array([-0.2, 0, 0.1, 0, 0, 0])
    with_zero = EnvConfig(reward_abs_weights=(0.0,) * 6)
    assert reward(obs, np.zeros(2), EnvConfig()) == reward(obs, np.zeros(2), with_zero)


def test_reward_is_negative_away_from_target():
    env = CraneEnv(EnvConfig())
    env.reset(seed=0, options={'scenario': Scenario(1e4, 20.0, 10.0, 10.0, None)})
    _, r, _, _, _ = env.step(np.zeros(2))
    assert r < 0


# ---------------------------------------------------------------- нарушения

def test_speed_violation_terminates():
    s = Scenario(mass=2000.0, x_target=40.0, l0=10.0, l_target=10.0, gust=None)
    env = CraneEnv(EnvConfig())
    env.reset(seed=0, options={'scenario': s})
    for _ in range(800):
        _, r, term, trunc, info = env.step(np.array([1.0, 0.0]))
        if term:
            break
    assert term and not trunc
    assert info['violation'] == 'cart speed' and r < -50


def test_cable_length_violation_terminates():
    env = CraneEnv(EnvConfig())
    env.reset(seed=0, options={'scenario': REST})
    for _ in range(800):
        _, r, term, _, info = env.step(np.array([0.0, 1.0]))   # всё время травим трос
        if term:
            break
    assert term and info['violation'] == 'cable length' and r < -50


def test_model_exception_terminates(monkeypatch):
    def boom(*args, **kwargs):
        raise envmod.InadmissibleMotion('Cable tension must be positive')
    env = CraneEnv(EnvConfig())
    env.reset(seed=0)
    monkeypatch.setattr(envmod, 'dynamics', boom)
    _, r, term, _, info = env.step(np.zeros(2))
    assert term and info['violation'].startswith('model') and r < -50


# ---------------------------------------------------------------- конец по времени

def test_time_limit_truncates_not_terminates():
    env = CraneEnv(EnvConfig(episode_time=1.0))
    env.reset(seed=0, options={'scenario': REST})
    for _ in range(20):
        _, _, term, trunc, info = env.step(np.zeros(2))
    assert trunc and not term and info['violation'] is None


# ---------------------------------------------------------------- запаздывание

def test_force_delay_and_reset():
    cfg = EnvConfig(force_delay=0.1)                       # 0.1 с = 2 шага по 0.05 с
    s = Scenario(1e4, 20.0, 10.0, 10.0, None)
    env = CraneEnv(cfg)
    env.reset(seed=0, options={'scenario': s})
    v = [env.step(np.array([1.0, 0.0]))[4]['state'][1] for _ in range(3)]
    assert v[0] == 0 and v[1] == 0 and v[2] > 0            # сила доходит на 3-м шаге
    env.reset(seed=0, options={'scenario': s})
    assert env.step(np.zeros(2))[4]['state'][1] == 0       # старые команды не протекли


def test_no_delay_by_default():
    env = CraneEnv(EnvConfig())
    env.reset(seed=0, options={'scenario': Scenario(1e4, 20.0, 10.0, 10.0, None)})
    assert env.step(np.array([1.0, 0.0]))[4]['state'][1] > 0


def test_hoist_is_not_delayed():
    env = CraneEnv(EnvConfig(force_delay=0.2))
    env.reset(seed=0, options={'scenario': REST})
    assert env.step(np.array([0.0, 1.0]))[4]['state'][5] > 0


# ---------------------------------------------------------------- Эйлер

def test_euler_runs_and_differs():
    s = Scenario(1e4, 20.0, 10.0, 10.0, None)
    finals = []
    for integ, dt in (('rk4', 0.01), ('euler', 0.05)):
        env = CraneEnv(EnvConfig(integrator=integ, sim_dt=dt))
        env.reset(seed=0, options={'scenario': s})
        for _ in range(100):
            info = env.step(np.array([0.3, 0.0]))[4]
        finals.append(info['state'])
    assert np.isfinite(finals).all()
    assert not np.allclose(finals[0], finals[1], atol=1e-6)


def test_unknown_integrator_fails_early():
    with pytest.raises(ValueError):
        CraneEnv(EnvConfig(integrator='magic'))
