"""Тесты задачи 5: общий код оценки регуляторов."""
import numpy as np
import pytest

from ml.config import EnvConfig
from ml.evaluate import (PDAdapter, ZeroController, evaluate, make_scenarios, residual_sway,
                         run_episode, settling_time, summarize)
from ml.scenarios import Scenario

REST = Scenario(mass=1e4, x_target=0.0, l0=10.0, l_target=10.0, gust=None)


# ---------------------------------------------------------------- метрики на искусственных данных

def test_settling_time_synthetic():
    t = np.linspace(0, 10, 201)
    obs = np.zeros((201, 6))
    obs[t < 3, 0] = 1.0                          # первые 3 с далеко от цели
    assert settling_time(t, obs) == pytest.approx(3.0, abs=0.05)
    obs[-1, 4] = 0.1                             # качнулось в самом конце → не успокоился
    assert np.isnan(settling_time(t, obs))


def test_settling_time_requires_cable_length():
    t = np.linspace(0, 10, 201)
    obs = np.zeros((201, 6))
    obs[:, 2] = 0.5                              # тележка и груз на месте, а трос на 0.5 м длиннее нужного
    assert np.isnan(settling_time(t, obs))
    obs[t >= 6, 2] = 0.0                         # к 6 с трос вышел на нужную длину
    assert settling_time(t, obs) == pytest.approx(6.0, abs=0.05)


def test_residual_sway():
    t = np.linspace(0, 10, 201)
    obs = np.zeros((201, 6))
    obs[t > 6, 4] = 0.02
    assert residual_sway(t, obs, window=5.0) == pytest.approx(0.02)
    assert residual_sway(t, obs, window=3.0) == pytest.approx(0.02)
    obs[t > 6, 4] = 0.0
    obs[t < 4, 4] = 0.5                          # качалось только в начале — в окно не попадает
    assert residual_sway(t, obs, window=5.0) == 0


# ---------------------------------------------------------------- прогон эпизода

def test_zero_controller_at_rest_succeeds():
    r = run_episode(ZeroController(), REST, EnvConfig(episode_time=5.0))
    assert r.success and r.settle_time == 0 and not r.terminated
    assert r.t.shape == (101,) and r.obs.shape == (101, 6) and r.actions.shape == (100, 2)
    assert r.episode_return == 0


def test_zero_controller_far_from_target_fails():
    s = Scenario(mass=1e4, x_target=20.0, l0=10.0, l_target=10.0, gust=None)
    r = run_episode(ZeroController(), s, EnvConfig(episode_time=5.0))
    assert not r.success and not r.terminated and np.isnan(r.settle_time)
    assert r.final_pos_error == pytest.approx(20.0)
    assert r.episode_return < 0


def test_violation_is_recorded():
    class FullThrottle:
        def reset(self, scenario):
            pass

        def act(self, obs_phys):
            return np.array([1e9, 0.0])          # «в пол»; среда обрежет до f_max

    s = Scenario(mass=2000.0, x_target=40.0, l0=10.0, l_target=10.0, gust=None)
    r = run_episode(FullThrottle(), s, EnvConfig())
    assert r.terminated and r.violation == 'cart speed' and not r.success
    assert np.all(np.abs(r.actions[:, 0]) <= EnvConfig().f_max)   # записано применённое


def test_controller_gets_scenario_on_reset():
    seen = []

    class Spy(ZeroController):
        def reset(self, scenario):
            seen.append(scenario)

    run_episode(Spy(), REST, EnvConfig(episode_time=1.0))
    assert seen == [REST]


# ---------------------------------------------------------------- наборы сценариев и сводка

def test_make_scenarios_is_reproducible_and_distinct():
    a = make_scenarios('nominal', range(1000, 1005))
    b = make_scenarios('nominal', range(1000, 1005))
    assert a == b
    assert len({s.x_target for s in a}) == 5
    assert all(20000 <= s.mass <= 30000 for s in make_scenarios('heavy', range(3)))


def test_summary():
    cfg = EnvConfig(episode_time=2.0)
    far = Scenario(mass=1e4, x_target=20.0, l0=10.0, l_target=10.0, gust=None)
    rs = evaluate(ZeroController(), [REST, REST, far], cfg)
    s = summarize(rs)
    assert {'n', 'success_rate', 'settle_median', 'settle_p90', 'sway_mean_deg',
            'return_mean', 'violations'} <= s.keys()
    assert s['n'] == 3 and s['success_rate'] == pytest.approx(2 / 3)
    assert s['settle_median'] == 0 and s['violations'] == {}


# ---------------------------------------------------------------- ПД напарника через нашу среду

def test_pd_adapter_reaches_target():
    s = Scenario(mass=8000.0, x_target=20.0, l0=12.0, l_target=10.0, gust=None)
    r = run_episode(PDAdapter(), s, EnvConfig())
    assert not r.terminated, r.violation
    assert r.success and r.final_pos_error < 0.1
