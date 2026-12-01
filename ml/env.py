"""Среда Gymnasium для крана. ЭТОТ ФАЙЛ ПИШЕШЬ ТЫ.

Порядок работы:
  Шаг А (сегодня) — четыре маленькие функции-«переводчика» ниже. Тесты:
        .venv/bin/python -m pytest tests/test_ml_env_pure.py -v
  Шаг Б — класс CraneEnv (reset / step). Нужна модель напарника (crane/), тесты:
        .venv/bin/python -m pytest tests/test_ml_env.py -v

Два порядка чисел — не перепутай:
  state у напарника:  (x,      ẋ, θ, θ̇, l,      l̇)      — индексы 0..5
  obs у нас:          (x − xT, ẋ, l − lT, l̇, θ, θ̇)
"""
from __future__ import annotations

import numpy as np

from ml.config import EnvConfig
from ml.scenarios import Scenario


# ---------------------------------------------------------------- Шаг А

def obs_from_state(state: np.ndarray, scenario: Scenario) -> np.ndarray:
    """Из состояния модели — в наблюдение агента (физические единицы, СИ).

        Пример: state = (1, 2, 3, 4, 5, 6), x_target = 10, l_target = 7
                → obs = (-9, 2, -2, 6, 3, 4)
        Подсказка: достань x, ẋ, θ, θ̇, l, l̇ по индексам и собери np.array в новом порядке.
        """
    return np.array([
        state[0] - scenario.x_target,
        state[1],
        state[4] - scenario.l_target,
        state[5],
        state[2],
        state[3]
    ])


def normalize_obs(obs_phys: np.ndarray, cfg: EnvConfig) -> np.ndarray:
    """Делим каждое число на его «типичный размер» из cfg.obs_scale → числа порядка 1.

        Нейросеть плохо учится, когда один вход ~40 (метры), а другой ~0.01 (радианы).
        Вернуть np.float32 — так требует Gymnasium.
        """
    obs_phys = obs_phys / cfg.obs_scale
    obs_phys = obs_phys.astype(np.float32)

    return obs_phys


def to_physical_action(a: np.ndarray, cfg: EnvConfig) -> np.ndarray:
    """Действие нейросети (два числа в [-1, 1]) → (Fx в Н, ul в м/с²).

    Сначала обрежь a в [-1, 1] (np.clip), потом умножь на (f_max, hoist_acc_max).
    """

    a = np.clip(a, -1, 1)
    return a * np.array([cfg.f_max, cfg.hoist_acc_max])

def to_normalized_action(phys: np.ndarray, cfg: EnvConfig) -> np.ndarray:
    """Обратное к to_physical_action. Понадобится, чтобы ПД напарника работал через ту же среду."""

    return phys / np.array([cfg.f_max, cfg.hoist_acc_max])


def saturate_hoist(ul: float, l_dot: float, cfg: EnvConfig) -> float:
    """Ограничить ускорение лебёдки так, чтобы:
       1) |ul| ≤ hoist_acc_max;
       2) после шага скорость не превысила предел: |l_dot + ul·control_dt| ≤ hoist_speed_max.

    Подсказка ко второму: из неравенства найди, в каком интервале [ul_lo, ul_hi] может быть ul,
    и обрежь в него. Пример: l_dot = 0.98, control_dt = 0.05 → ul ≤ (1.0 − 0.98)/0.05 = 0.4.
    """
    ul = np.clip(ul, (-cfg.hoist_speed_max - l_dot) / cfg.control_dt, (cfg.hoist_speed_max - l_dot) / cfg.control_dt)
    ul = np.clip(ul, -cfg.hoist_acc_max, cfg.hoist_acc_max)
    return ul


# ---------------------------------------------------------------- Шаг Б (после шага А)
#
# class CraneEnv(gymnasium.Env):
#     observation_space = Box(-inf, inf, (6,), float32)
#     action_space      = Box(-1, 1, (2,), float32)
#
#     reset(seed=None, options=None) -> (obs_norm, info)
#         сценарий: options['scenario'] если передан, иначе sampler(self.np_random, cfg)
#         старт из покоя: state = (0, 0, 0, 0, l0, 0), step_count = 0
#
#     step(a) -> (obs_norm, reward, terminated, truncated, info)
#         1. a → (Fx, ul) физические; ul через saturate_hoist
#         2. round(control_dt / sim_dt) раз: state = rk4_step(rhs, t, state, sim_dt)
#            rhs(t, s) = dynamics(s, Fx, params, hoist_acceleration=ul,
#                                 wind_force=wind_force(gust(t)), mode='force')
#         3. step_count += 1; t = step_count * control_dt   (не накапливать t += dt!)
#         4. truncated = t >= episode_time
#         5. info = {'obs_phys', 'state', 't', 'violation': None}
#
# Подробности и тесты — в плане, задача 3. Награду и штрафы делаем в задаче 4.
