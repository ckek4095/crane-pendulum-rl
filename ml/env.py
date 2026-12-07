from __future__ import annotations

import numpy as np
from collections import deque

from ml.config import EnvConfig
from ml.scenarios import Scenario

import gymnasium as gym
from gymnasium import spaces

from crane.integrators import rk4_step
from crane.integrators import euler_step
from crane.model import dynamics
from crane.model import InadmissibleMotion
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

def reward(obs, a, cfg):
    """−dt · (Σ w·obs² + Σ u·|obs| + w_a·‖a‖²): штраф за отклонение от цели и за усилие."""

    state_penalty = np.sum(np.asarray(cfg.reward_weights) * (obs**2))
    abs_penalty = np.sum(np.asarray(cfg.reward_abs_weights) * np.abs(obs))
    action_penalty = cfg.action_weight * np.sum(a ** 2)
    return float(-cfg.control_dt * (state_penalty + abs_penalty + action_penalty))

def goal_bonus(obs_phys, cfg):
    if abs(obs_phys[0]) < cfg.goal_pos_tol and abs(obs_phys[4]) < cfg.goal_theta_tol and abs(obs_phys[2]) < cfg.goal_len_tol:
        return cfg.control_dt * cfg.goal_bonus
    else:
        return 0.0

def bell_bonus(obs_phys, cfg):
    """Два колокола: dt · (b · exp(−(Δx/w_x)² − (θ/w_θ)²) + b_трос · exp(−(Δl/w_l)²))."""
    return cfg.control_dt * ((cfg.bell_bonus * np.exp(-(obs_phys[0]/cfg.bell_width_x)**2 - (obs_phys[4]/cfg.bell_width_theta)**2)) + (cfg.bell_len_bonus * np.exp(- (obs_phys[2] / cfg.bell_width_l)**2)))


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
        if cfg.integrator == "rk4":
            self._integrate = rk4_step
        elif cfg.integrator == "euler":
            self._integrate = euler_step
        else:
            raise ValueError(f"unknown integrator: {cfg.integrator!r}")

        self.sampler = sampler
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(6,), dtype=np.float32)
        self.action_space = spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        if options is not None and 'scenario' in options:
            self.scenario = options['scenario']
        else:
            self.scenario = self.sampler(self.np_random, self.cfg)
        k = round(self.cfg.force_delay / self.cfg.control_dt)
        self.force_queue = deque([0.0]) * k

        self.params = CraneParams(cart_mass=self.cfg.cart_mass, load_mass=self.scenario.mass, length=self.scenario.l0, gravity=self.cfg.gravity)

        self.state = np.array([self.scenario.x0, self.scenario.v0, self.scenario.theta0, self.scenario.omega0, self.scenario.l0, 0], dtype=float)
        self.step_count = 0
        return self._observe()

    def step(self, action):
        cfg = self.cfg
        q = self.force_queue
        Fx, ul = to_physical_action(action, cfg)
        q.append(Fx)
        Fx = q.popleft()
        ul = saturate_hoist(ul, self.state[5], cfg)

        def rhs(t,s):
            gust = self.scenario.gust
            speed = 0.0 if gust is None else gust(t)
            Fw = wind_force(speed, cfg.wind_area, cfg.wind_cd, cfg.air_density)
            return dynamics(s, Fx, self.params, hoist_acceleration=ul, wind_force=Fw, mode='force')

        n = round(cfg.control_dt / cfg.sim_dt)
        t0 = self.step_count * cfg.control_dt

        violation = None

        try:
            for i in range(n):
                self.state = self._integrate(rhs, t0+ i * cfg.sim_dt, self.state, cfg.sim_dt)
        except InadmissibleMotion as e:
            violation = 'model: ' + str(e)

        if violation is None:
            if abs(self.state[1]) > self.cfg.v_max:
                violation = 'cart speed'
            elif self.state[4] < self.cfg.l_min or self.state[4] > self.cfg.l_max:
                violation = 'cable length'

        terminated = violation is not None

        self.step_count += 1
        truncated = self.step_count * cfg.control_dt >= cfg.episode_time

        obs, info = self._observe()
        obs_phys = info['obs_phys']
        r = reward(obs, np.clip(action, -1, 1), cfg) + goal_bonus(obs_phys, cfg) + bell_bonus(obs_phys, cfg)
        if terminated:
            r = r - self.cfg.violation_penalty
        info['violation'] = violation
        return obs, r, terminated, truncated, info

    def _observe(self):
        obs_phys = obs_from_state(self.state, self.scenario)
        t = self.step_count * self.cfg.control_dt
        obs_norm = normalize_obs(obs_phys, self.cfg)
        info = {'obs_phys': obs_phys, 'state': self.state, 't': t, 'violation': None}
        return obs_norm, info