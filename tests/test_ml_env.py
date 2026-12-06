"""Тесты шага Б: класс CraneEnv поверх модели напарника."""
import numpy as np
import pytest

from crane.integrators import rk4_step
from crane.model import dynamics
from crane.params import CraneParams
from ml.config import EnvConfig
from ml.env import CraneEnv
from ml.scenarios import Scenario
from ml.wind import CosGust

REST = Scenario(mass=1e4, x_target=0.0, l0=10.0, l_target=10.0, gust=None)


def test_reset_returns_obs_and_info():
    env = CraneEnv(EnvConfig())
    obs, info = env.reset(seed=0, options={'scenario': REST})
    assert obs.shape == (6,) and obs.dtype == np.float32
    np.testing.assert_allclose(info['obs_phys'], 0)
    assert info['t'] == 0 and info['violation'] is None


def test_reset_without_scenario_uses_sampler_and_seed():
    env = CraneEnv(EnvConfig())
    a, _ = env.reset(seed=3)
    b, _ = env.reset(seed=3)
    c, _ = env.reset(seed=4)
    np.testing.assert_array_equal(a, b)          # тот же seed → тот же сценарий
    assert not np.array_equal(a, c)              # другой seed → другой


def test_rest_stays_at_rest():
    env = CraneEnv(EnvConfig())
    env.reset(seed=0, options={'scenario': REST})
    for _ in range(20):
        obs, r, term, trunc, info = env.step(np.zeros(2))
    np.testing.assert_allclose(obs, 0, atol=1e-12)
    assert r == 0 and not term and not trunc


def test_time_is_exact():
    env = CraneEnv(EnvConfig())
    env.reset(seed=0, options={'scenario': REST})
    for _ in range(20):
        info = env.step(np.zeros(2))[4]
    assert info['t'] == 1.0                      # ровно, без накопленной ошибки


def test_step_matches_partner_rk4():
    cfg = EnvConfig()
    s = Scenario(mass=8000.0, x_target=20.0, l0=12.0, l_target=12.0, gust=None)
    env = CraneEnv(cfg)
    env.reset(seed=0, options={'scenario': s})
    info = env.step(np.array([0.5, 0.0]))[4]
    params = CraneParams(cart_mass=cfg.cart_mass, load_mass=8000.0, length=12.0, gravity=cfg.gravity)
    y = np.array([0, 0, 0, 0, 12.0, 0])
    rhs = lambda t, y: dynamics(y, 0.5 * cfg.f_max, params)
    for i in range(5):
        y = rk4_step(rhs, i * cfg.sim_dt, y, cfg.sim_dt)
    np.testing.assert_allclose(info['state'], y, atol=1e-12)


def test_wind_moves_the_load():
    s = Scenario(mass=5000.0, x_target=0.0, l0=10.0, l_target=10.0, gust=CosGust(0.0, 4.0, 15.0))
    env = CraneEnv(EnvConfig())
    env.reset(seed=0, options={'scenario': s})
    for _ in range(40):
        info = env.step(np.zeros(2))[4]
    assert abs(info['state'][2]) > 1e-3          # ветер отклонил груз


def test_hoist_is_saturated_inside_env():
    cfg = EnvConfig()
    env = CraneEnv(cfg)
    env.reset(seed=0, options={'scenario': REST})
    for _ in range(100):
        info = env.step(np.array([0.0, 1.0]))[4]   # всё время «тянуть вниз» на максимум
    assert abs(info['state'][5]) <= cfg.hoist_speed_max + 1e-9


def test_episode_truncates_by_time():
    env = CraneEnv(EnvConfig(episode_time=1.0))
    env.reset(seed=0, options={'scenario': REST})
    for k in range(20):
        _, _, term, trunc, _ = env.step(np.zeros(2))
        assert trunc == (k == 19) and not term


def test_gymnasium_api():
    from gymnasium.utils.env_checker import check_env
    check_env(CraneEnv(EnvConfig()), skip_render_check=True)


def test_reset_uses_scenario_start_state():
    s = Scenario(mass=8000.0, x_target=20.0, l0=12.0, l_target=10.0, gust=None,
                 x0=25.0, v0=-1.0, theta0=0.05, omega0=-0.02)
    env = CraneEnv(EnvConfig())
    _, info = env.reset(seed=0, options={'scenario': s})
    np.testing.assert_allclose(info['state'], [25.0, -1.0, 0.05, -0.02, 12.0, 0.0])
    np.testing.assert_allclose(info['obs_phys'], [5.0, -1.0, 2.0, 0.0, 0.05, -0.02])


def test_training_env_with_random_start():
    env = CraneEnv(EnvConfig(random_start_prob=1.0))
    _, info = env.reset(seed=0)
    assert info['state'][1] != 0 and info['state'][2] != 0    # стартовали в движении и с качанием
