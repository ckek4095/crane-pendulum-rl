"""Тесты шага А: функции-переводчики. Модель напарника не нужна."""
import numpy as np
import pytest

from ml.config import EnvConfig
from ml.env import (normalize_obs, obs_from_state, saturate_hoist,
                    to_normalized_action, to_physical_action)
from ml.scenarios import Scenario


def test_obs_order():
    s = Scenario(mass=1e4, x_target=10.0, l0=7.0, l_target=7.0, gust=None)
    np.testing.assert_array_equal(obs_from_state(np.array([1, 2, 3, 4, 5, 6.0]), s),
                                  [-9, 2, -2, 6, 3, 4])


def test_normalize_obs():
    cfg = EnvConfig()
    out = normalize_obs(np.array(cfg.obs_scale), cfg)
    assert out.dtype == np.float32
    np.testing.assert_allclose(out, np.ones(6))


def test_action_roundtrip():
    cfg = EnvConfig()
    a = np.array([0.3, -0.7])
    np.testing.assert_allclose(to_normalized_action(to_physical_action(a, cfg), cfg), a)


def test_action_is_clipped():
    cfg = EnvConfig()
    np.testing.assert_allclose(to_physical_action(np.array([5.0, -5.0]), cfg),
                               [cfg.f_max, -cfg.hoist_acc_max])


@pytest.mark.parametrize('ul, l_dot', [(0.5, 0.98), (-0.5, -0.98), (0.5, 0.0), (-3.0, 0.2), (0.1, 1.0)])
def test_hoist_saturation(ul, l_dot):
    cfg = EnvConfig()
    out = saturate_hoist(ul, l_dot, cfg)
    assert abs(out) <= cfg.hoist_acc_max + 1e-12
    assert abs(l_dot + out * cfg.control_dt) <= cfg.hoist_speed_max + 1e-12


def test_hoist_saturation_keeps_small_values():
    assert saturate_hoist(0.2, 0.0, EnvConfig()) == pytest.approx(0.2)
