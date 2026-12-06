"""Сценарии: что именно везём в этом эпизоде.

Сценарий — это всё, что меняется от эпизода к эпизоду: масса груза, куда везти,
длина троса, порыв ветра и (только при обучении) начальное состояние тележки и груза.
Агент сценарий НЕ видит, только его последствия.

Случайность только через переданный rng: один seed → один и тот же сценарий.
Валидация — seed 1000–1999, итоговый тест — 2000+.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Callable, Optional

import numpy as np

from ml.config import EnvConfig
from ml.wind import CosGust, DoubleGust, StepGust

# Диапазоны обучения (домены рандомизации)
TRAIN_MASS = (2000.0, 20000.0)       # кг
HEAVY_MASS = (20000.0, 30000.0)      # кг, только тест обобщения
TARGET_X = (10.0, 40.0)              # м
CABLE_L = (6.0, 20.0)                # м
GUST_PROB = 0.7
GUST_PEAK = (0.0, 15.0)              # м/с
GUST_DURATION = (3.0, 10.0)          # с
STEP_PEAK = (8.0, 15.0)              # м/с
STEP_DURATION = (3.0, 8.0)           # с

# Случайный старт (только обучение, с вероятностью cfg.random_start_prob):
# тележка где угодно от нуля до «проехала цель на START_PAST», уже едет и груз уже качается.
# Так агент видит ситуации «надо тормозить», «надо назад», «надо гасить качание».
START_PAST = 10.0                    # м: насколько можно оказаться за целью
START_SPEED = 1.5                    # м/с: |v0| ≤ этого (предел тележки — 2.5)
START_ANGLE = np.deg2rad(5.0)        # рад: |θ0| ≤ 5°
START_OMEGA = 0.1                    # рад/с: |θ̇0| ≤ этого


@dataclass(frozen=True)
class Scenario:
    mass: float
    x_target: float
    l0: float
    l_target: float
    gust: Optional[Callable[[float], float]]
    # начальное состояние; в проверочных сценариях всегда покой, как в задании
    x0: float = 0.0                  # м
    v0: float = 0.0                  # м/с
    theta0: float = 0.0              # рад
    omega0: float = 0.0              # рад/с


def _latest_end(cfg: EnvConfig) -> float:
    return cfg.episode_time - cfg.gust_quiet_time


def _cos_gust(rng: np.random.Generator, cfg: EnvConfig, start=0.0, end=None) -> CosGust:
    end = _latest_end(cfg) if end is None else end
    duration = rng.uniform(*GUST_DURATION)
    duration = min(duration, end - start)
    t0 = rng.uniform(start, end - duration)
    return CosGust(t0=t0, duration=duration, peak=rng.uniform(*GUST_PEAK))


def _base(rng: np.random.Generator, mass_range) -> dict:
    return dict(
        mass=rng.uniform(*mass_range),
        x_target=rng.uniform(*TARGET_X),
        l0=rng.uniform(*CABLE_L),
        l_target=rng.uniform(*CABLE_L),
    )


def _rest_scenario(rng: np.random.Generator, cfg: EnvConfig) -> Scenario:
    base = _base(rng, TRAIN_MASS)
    gust = _cos_gust(rng, cfg) if rng.uniform() < GUST_PROB else None
    return Scenario(gust=gust, **base)


def _random_start(rng: np.random.Generator, s: Scenario) -> Scenario:
    return replace(
        s,
        x0=rng.uniform(0.0, s.x_target + START_PAST),
        v0=rng.uniform(-START_SPEED, START_SPEED),
        theta0=rng.uniform(-START_ANGLE, START_ANGLE),
        omega0=rng.uniform(-START_OMEGA, START_OMEGA),
    )


def sample_training_scenario(rng: np.random.Generator, cfg: EnvConfig) -> Scenario:
    # Числа для случайного старта тянутся из rng ПОСЛЕ основных: при random_start_prob = 0
    # сценарии совпадают с прежними, а груз/цель/ветер не зависят от того, включён ли старт.
    s = _rest_scenario(rng, cfg)
    if cfg.random_start_prob > 0 and rng.uniform() < cfg.random_start_prob:
        s = _random_start(rng, s)
    return s


def sample_test_scenario(rng: np.random.Generator, cfg: EnvConfig, kind: str) -> Scenario:
    if kind == 'nominal':
        return _rest_scenario(rng, cfg)              # проверка — всегда из покоя
    if kind == 'heavy':
        base = _base(rng, HEAVY_MASS)
        gust = _cos_gust(rng, cfg) if rng.uniform() < GUST_PROB else None
        return Scenario(gust=gust, **base)
    if kind == 'step_gust':
        base = _base(rng, TRAIN_MASS)
        duration = rng.uniform(*STEP_DURATION)
        t0 = rng.uniform(0.0, _latest_end(cfg) - duration)
        return Scenario(gust=StepGust(t0=t0, duration=duration, peak=rng.uniform(*STEP_PEAK)), **base)
    if kind == 'double_gust':
        base = _base(rng, TRAIN_MASS)
        mid = _latest_end(cfg) / 2
        first = _cos_gust(rng, cfg, 0.0, mid)
        second = _cos_gust(rng, cfg, mid, _latest_end(cfg))
        return Scenario(gust=DoubleGust(first, second), **base)
    raise ValueError(f'unknown scenario kind: {kind!r}')
