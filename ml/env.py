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

import gymnasium as gym
from gymnasium import spaces

from crane.integrators import rk4_step
from crane.model import dynamics
from crane.params import CraneParams
from ml.scenarios import sample_training_scenario
from ml.wind import wind_force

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


class CraneEnv(gym.Env):
    def __init__(self, cfg=EnvConfig(), sampler=sample_training_scenario):
        self.cfg = cfg
        self.sampler = sampler
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(6,), dtype=np.float32)
        self.action_space = spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        # TODO 1: self.scenario = из options['scenario'], если он передан,
        #         иначе self.sampler(self.np_random, self.cfg)
        if options is not None and 'scenario' in options:
            self.scenario = options['scenario']
        else:
            self.scenario = self.sampler(self.np_random, self.cfg)

        # TODO 2: self.params = CraneParams(cart_mass=..., load_mass=..., length=..., gravity=...)
        #         (масса груза и длина — из сценария, остальное — из cfg)
        self.params = CraneParams(cart_mass=self.cfg.cart_mass, load_mass=self.scenario.mass, length=self.scenario.l0, gravity=self.cfg.gravity)

        # TODO 3: self.state = покой: x=0, всё по нулям, кроме длины троса l0
        #         self.step_count = 0
        self.state = np.array([0,0,0,0, self.scenario.l0, 0], dtype=float)
        self.step_count = 0
        return self._observe()

    def step(self, action):
        cfg = self.cfg
        # TODO 4: action → Fx, ul;  ul ещё через saturate_hoist (текущая l̇ лежит в self.state[5])
        Fx, ul = to_physical_action(action, cfg)
        ul = saturate_hoist(ul, self.state[5], cfg)

        # TODO 5: def rhs(t, s): ... — внутри dynamics(...) и сила ветра
        #         (если self.scenario.gust is None — ветра нет, сила 0)

        def rhs(t,s):
            gust = self.scenario.gust
            speed = 0.0 if gust is None else gust(t)
            Fw = wind_force(speed, cfg.wind_area, cfg.wind_cd, cfg.air_density)
            return dynamics(s, Fx, self.params, hoist_acceleration=ul, wind_force=Fw, mode='force')
        # TODO 6: цикл подшагов; время подшага i = t0 + i·sim_dt, где t0 = step_count·control_dt

        n = round(cfg.control_dt / cfg.sim_dt)
        t0 = self.step_count * cfg.control_dt

        for i in range(n):
            self.state = rk4_step(rhs, t0+ i * cfg.sim_dt, self.state, cfg.sim_dt)
        # TODO 7: self.step_count += 1;  truncated = (время ≥ episode_time)
        self.step_count += 1
        truncated = self.step_count * cfg.control_dt >= cfg.episode_time

        obs, info = self._observe()
        return obs, 0.0, False, truncated, info

    def _observe(self):
        # TODO 8: общий кусок для reset и step. Вернуть (obs_norm, info), где
        #         info = {'obs_phys': ..., 'state': ..., 't': ..., 'violation': None}

        obs_phys = obs_from_state(self.state, self.scenario)
        t = self.step_count * self.cfg.control_dt
        obs_norm = normalize_obs(obs_phys, self.cfg)
        info = {'obs_phys': obs_phys, 'state': self.state, 't': t, 'violation': None}
        return obs_norm, info