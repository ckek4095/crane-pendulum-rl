"""Все числа среды в одном месте (проверка №7 задания: никаких констант внутри функций)."""
from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class EnvConfig:
    # кран
    cart_mass: float = 5000.0          # кг
    gravity: float = 9.81              # м/с²
    f_max: float = 20000.0             # Н, предел силы привода тележки
    v_max: float = 2.5                 # м/с, предел скорости тележки
    hoist_acc_max: float = 0.5         # м/с², предел ускорения лебёдки
    hoist_speed_max: float = 1.0       # м/с, предел скорости лебёдки
    l_min: float = 5.0                 # м
    l_max: float = 25.0                # м

    # время
    control_dt: float = 0.05           # с: регулятор решает 20 раз в секунду
    sim_dt: float = 0.01               # с: шаг интегратора (5 подшагов на одно решение)
    episode_time: float = 40.0         # с
    integrator: str = 'rk4'            # 'rk4' или 'euler'
    force_delay: float = 0.0           # с: запаздывание привода (испытание «ошибка модели»)
    random_start_prob: float = 0.0     # доля обучающих эпизодов со случайным стартом (см. scenarios.py)

    # ветер
    wind_area: float = 15.7            # м²
    wind_cd: float = 1.2
    air_density: float = 1.2           # кг/м³
    gust_quiet_time: float = 10.0      # с: порыв обязан стихнуть за столько до конца эпизода

    # наблюдение и награда
    obs_scale: tuple[float, ...] = (40.0, 2.5, 20.0, 1.0, 0.1, 0.1)   # (Δx, ẋ, Δl, l̇, θ, θ̇)
    reward_weights: tuple[float, ...] = (1.0, 0.1, 0.5, 0.1, 1.0, 0.5)
    reward_abs_weights: tuple[float, ...] = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)  # веса при |obs|: тяга к цели и вблизи неё
    action_weight: float = 0.01
    violation_penalty: float = 100.0
    # бонус за удержание у цели: +goal_bonus в секунду, пока |x − x_T| < goal_pos_tol, |l − l_T| < goal_len_tol
    # и |θ| < goal_theta_tol.
    # Допуски — те же, что в критерии успеха (evaluate.settling_time): награда поощряет ровно «успех».
    goal_bonus: float = 0.0
    goal_pos_tol: float = 0.1                    # м
    goal_len_tol: float = 0.1                    # м: трос тоже должен выйти на заданную длину
    goal_theta_tol: float = math.radians(0.5)    # рад (0.5°)
    # «колокола» — гладкие бонусы в секунду, максимальные на цели. Их ДВА, и они СКЛАДЫВАЮТСЯ:
    #   bell_bonus     · exp(−(Δx/bell_width_x)² − (θ/bell_width_theta)²)   — тележка на месте и груз спокоен
    #   bell_len_bonus · exp(−(Δl/bell_width_l)²)                           — трос нужной длины
    # В одной экспоненте (произведение = «И») бонус почти пропадал, пока трос не выставлен (try17).
    # Сумма даёт два независимых сигнала. В 0.5 м от цели колокол даёт 37%, в 1 м — 2%.
    bell_bonus: float = 0.0
    bell_len_bonus: float = 0.0
    bell_width_x: float = 0.5                    # м
    bell_width_l: float = 0.5                    # м
    bell_width_theta: float = math.radians(1.0)  # рад (1°)

    @classmethod
    def from_dict(cls, d: dict) -> EnvConfig:
        """Обратно к dataclasses.asdict после JSON: списки снова становятся кортежами.

        JSON не знает кортежей и сохраняет (40.0, 2.5, …) как список [40.0, 2.5, …];
        без обратного перевода конфиг из meta.json не был бы равен исходному.
        """
        return cls(**{k: tuple(v) if isinstance(v, list) else v for k, v in d.items()})
