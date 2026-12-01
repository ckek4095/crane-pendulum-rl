"""Ветер: сила на контейнер и профили порывов.

Профиль порыва — объект, который по времени t возвращает скорость ветра (м/с),
и знает, когда порыв закончился (end_time). Среда каждый подшаг спрашивает
у профиля скорость и переводит её в силу через wind_force.
"""
from __future__ import annotations

import math
from dataclasses import dataclass


def wind_force(speed: float, area: float = 15.7, cd: float = 1.2, rho: float = 1.2) -> float:
    """Сила ветра на груз, Н: F = ½·ρ·C_D·A·v·|v|.

    v·|v| вместо v² — чтобы сила меняла знак вместе с направлением ветра.
    15.7 м² — боковая грань 20-футового контейнера (6.06 × 2.59 м).
    """
    return 0.5 * rho * cd * area * speed * abs(speed)


@dataclass(frozen=True)
class CosGust:
    """Плавный порыв: от 0 до peak и обратно за duration секунд, начиная с t0."""
    t0: float
    duration: float
    peak: float

    @property
    def end_time(self) -> float:
        return self.t0 + self.duration

    def __call__(self, t: float) -> float:
        if t < self.t0 or t > self.end_time:
            return 0.0
        return 0.5 * self.peak * (1.0 - math.cos(2.0 * math.pi * (t - self.t0) / self.duration))


@dataclass(frozen=True)
class StepGust:
    """Резкий порыв-«ступенька»: подъём за ramp, полка, спад за ramp. Только для теста обобщения."""
    t0: float
    duration: float
    peak: float
    ramp: float = 0.5

    @property
    def end_time(self) -> float:
        return self.t0 + self.duration

    def __call__(self, t: float) -> float:
        if t < self.t0 or t > self.end_time:
            return 0.0
        rise = (t - self.t0) / self.ramp
        fall = (self.end_time - t) / self.ramp
        return self.peak * min(1.0, rise, fall)


@dataclass(frozen=True)
class DoubleGust:
    """Два плавных порыва подряд. Только для теста обобщения."""
    first: CosGust
    second: CosGust

    @property
    def end_time(self) -> float:
        return max(self.first.end_time, self.second.end_time)

    def __call__(self, t: float) -> float:
        return self.first(t) + self.second(t)
