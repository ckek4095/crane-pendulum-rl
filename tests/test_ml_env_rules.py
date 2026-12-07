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


# ---------------------------------------------------------------- бонус за удержание у цели
# goal_bonus(obs_phys, cfg) — отдельная функция в ml/env.py. Ей нужны ФИЗИЧЕСКИЕ наблюдения
# (метры и радианы), потому что допуски заданы в метрах и радианах, а reward получает нормированные.

def _bonus(obs_phys, cfg):
    from ml.env import goal_bonus                  # импорт внутри: пока функции нет, падают только эти тесты
    return goal_bonus(np.asarray(obs_phys, dtype=float), cfg)


def test_goal_bonus_inside_tolerance():
    cfg = EnvConfig(goal_bonus=2.0)
    obs = [0.05, 0.3, 0.05, 0.1, np.radians(0.3), 0.01]      # x, l и θ в допуске; скорости не проверяются
    assert _bonus(obs, cfg) == pytest.approx(cfg.control_dt * 2.0)   # «в секунду» → за шаг умножить на dt


@pytest.mark.parametrize('obs', [
    [0.0, 0, 0.15, 0, 0, 0],                       # трос на 0.15 м длиннее нужного
    [0.0, 0, -0.15, 0, 0, 0],                      # или короче
    [0.15, 0, 0, 0, 0, 0],                         # тележка дальше 0.1 м
    [-0.15, 0, 0, 0, 0, 0],                        # с другой стороны — тоже (модуль!)
    [0.0, 0, 0, 0, np.radians(0.6), 0],            # груз качнулся больше 0.5°
    [0.0, 0, 0, 0, -np.radians(0.6), 0],
])
def test_no_goal_bonus_outside_tolerance(obs):
    assert _bonus(obs, EnvConfig(goal_bonus=2.0)) == 0.0


def test_goal_bonus_is_off_by_default():
    assert _bonus(np.zeros(6), EnvConfig()) == 0.0


def test_goal_bonus_tolerances_come_from_config():
    obs = [0.15, 0, 0, 0, 0, 0]
    assert _bonus(obs, EnvConfig(goal_bonus=1.0, goal_pos_tol=0.2)) > 0


def test_step_adds_goal_bonus():
    """Среда стоит ровно на цели: с бонусом награда за шаг больше ровно на dt·b."""
    rs = []
    for b in (0.0, 1.0):
        env = CraneEnv(EnvConfig(goal_bonus=b))
        env.reset(options={'scenario': REST})
        rs.append(env.step(np.zeros(2))[1])
    assert rs[1] - rs[0] == pytest.approx(EnvConfig().control_dt * 1.0)


def test_success_criterion_uses_the_same_tolerances():
    from ml.evaluate import settling_time
    cfg = EnvConfig()
    t = np.array([0.0, 1.0])
    inside = [cfg.goal_pos_tol * 0.99, 0, cfg.goal_len_tol * 0.99, 0, cfg.goal_theta_tol * 0.99, 0]
    assert np.isfinite(settling_time(t, np.array([[0.0] * 6, inside])))
    assert _bonus(inside, EnvConfig(goal_bonus=1.0)) > 0                       # бонус согласен с успехом
    for i, tol in ((0, cfg.goal_pos_tol), (2, cfg.goal_len_tol), (4, cfg.goal_theta_tol)):
        outside = list(inside)
        outside[i] = tol * 1.01
        assert np.isnan(settling_time(t, np.array([[0.0] * 6, outside])))
        assert _bonus(outside, EnvConfig(goal_bonus=1.0)) == 0.0               # и тут тоже согласен


def test_step_bonus_uses_physical_observation():
    """Тележка в 0.5 м от цели — вне допуска 0.1 м, бонуса нет.

    Нормированное же наблюдение — 0.5 / 40 = 0.0125, оно «в допуске». Если передать в goal_bonus
    нормированные числа, бонус ошибочно начислится: этот тест такое ловит.
    """
    s = Scenario(mass=1e4, x_target=0.5, l0=10.0, l_target=10.0, gust=None)
    rs = []
    for b in (0.0, 1.0):
        env = CraneEnv(EnvConfig(goal_bonus=b))
        env.reset(options={'scenario': s})
        rs.append(env.step(np.zeros(2))[1])
    assert rs[1] == rs[0]


# ---------------------------------------------------------------- «колокол»
# bell_bonus(obs_phys, cfg) = control_dt · [ bell_bonus     · exp(−(Δx/w_x)² − (θ/w_θ)²)
#                                           + bell_len_bonus · exp(−(Δl/w_l)²) ]

def _bell(obs_phys, cfg):
    from ml.env import bell_bonus
    return bell_bonus(np.asarray(obs_phys, dtype=float), cfg)


def test_bell_is_full_at_target():
    cfg = EnvConfig(bell_bonus=2.0)
    assert _bell(np.zeros(6), cfg) == pytest.approx(cfg.control_dt * 2.0)


def test_bell_one_width_away_is_e_to_minus_one():
    cfg = EnvConfig(bell_bonus=1.0)
    full = cfg.control_dt
    assert _bell([cfg.bell_width_x, 0, 0, 0, 0, 0], cfg) == pytest.approx(full * np.exp(-1))
    assert _bell([-cfg.bell_width_x, 0, 0, 0, 0, 0], cfg) == pytest.approx(full * np.exp(-1))   # симметрично
    assert _bell([0, 0, 0, 0, cfg.bell_width_theta, 0], cfg) == pytest.approx(full * np.exp(-1))
    both = [cfg.bell_width_x, 0, 0, 0, cfg.bell_width_theta, 0]
    assert _bell(both, cfg) == pytest.approx(full * np.exp(-2))                                  # показатели складываются


def test_bell_ignores_other_observations():
    cfg = EnvConfig(bell_bonus=1.0)
    # скорости (элементы 1, 3, 5) в колокол не входят
    assert _bell([0.2, 2.0, 0.3, 0.5, 0.004, 0.3], cfg) == pytest.approx(_bell([0.2, 0, 0.3, 0, 0.004, 0], cfg))


def test_bell_is_smooth_and_grows_towards_target():
    cfg = EnvConfig(bell_bonus=1.0)
    values = [_bell([x, 0, 0, 0, 0, 0], cfg) for x in (2.0, 1.0, 0.5, 0.3, 0.1, 0.0)]
    assert all(a < b for a, b in zip(values, values[1:]))       # ближе — больше, без скачков-ступенек
    assert values[0] > 0                                         # и даже в 2 м не ровно ноль


def test_main_bell_does_not_depend_on_cable():
    cfg = EnvConfig(bell_bonus=1.0)                    # колокол троса выключен
    assert _bell([0, 0, 5.0, 0, 0, 0], cfg) == pytest.approx(cfg.control_dt)   # трос далеко — бонус по x полный


def test_cable_bell_is_its_own_term():
    cfg = EnvConfig(bell_len_bonus=2.0)                # основной колокол выключен
    assert _bell([30.0, 0, 0, 0, 0.2, 0], cfg) == pytest.approx(cfg.control_dt * 2.0)   # тележка далеко — не важно
    assert _bell([0, 0, cfg.bell_width_l, 0, 0, 0], cfg) == pytest.approx(cfg.control_dt * 2.0 * np.exp(-1))
    assert _bell([0, 0, -cfg.bell_width_l, 0, 0, 0], cfg) == pytest.approx(cfg.control_dt * 2.0 * np.exp(-1))


def test_two_bells_add_up():
    cfg = EnvConfig(bell_bonus=1.0, bell_len_bonus=2.0)
    assert _bell(np.zeros(6), cfg) == pytest.approx(cfg.control_dt * 3.0)      # на цели — оба полностью
    only_cable = [30.0, 0, 0, 0, 0, 0]                 # x далеко: первый ≈ 0, второй полный
    assert _bell(only_cable, cfg) == pytest.approx(cfg.control_dt * 2.0)
    only_cart = [0, 0, 30.0, 0, 0, 0]                  # трос далеко: второй ≈ 0, первый полный
    assert _bell(only_cart, cfg) == pytest.approx(cfg.control_dt * 1.0)


def test_bell_is_off_by_default():
    assert _bell(np.zeros(6), EnvConfig()) == 0.0


def test_step_adds_bell_from_physical_observation():
    """Тележка в 0.5 м от цели: бонус за шаг ровно dt · b · e⁻¹ (в нормированных числах был бы почти полный)."""
    s = Scenario(mass=1e4, x_target=0.5, l0=10.0, l_target=10.0, gust=None)
    rs = []
    for b in (0.0, 1.0):
        env = CraneEnv(EnvConfig(bell_bonus=b))
        env.reset(options={'scenario': s})
        rs.append(env.step(np.zeros(2))[1])
    assert rs[1] - rs[0] == pytest.approx(EnvConfig().control_dt * np.exp(-1), rel=1e-3)
