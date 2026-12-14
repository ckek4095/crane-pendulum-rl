"""Честный замер цены обучения: RK4 (шаг 0.01 с) против Эйлера (шаг 0.05 с).

    python -m ml.timing                 # по 200 тыс. шагов на каждый интегратор, по очереди, в одиночку

Финальные модели учились одновременно (5 процессов), поэтому их train_seconds искажены
толкотнёй за процессор. Здесь каждый вариант учится один, на спокойной машине, с теми же
настройками, что у финала; время пересчитывается на полные 3 млн шагов.
Отдельно мерится скорость самой физики (шагов среды в секунду, без нейросети).
Результат: results/timing.json.
"""
from __future__ import annotations

import argparse
import json
import tempfile
import time
from pathlib import Path

import numpy as np

from ml.config import EnvConfig
from ml.env import CraneEnv
from ml.train_ppo import train

FINAL = dict(bell_bonus=1.0, bell_len_bonus=1.0, obs_scale=(10.0, 2.5, 5.0, 1.0, 0.1, 0.1),
             reward_weights=(0.0625, 0.1, 0.03125, 0.1, 0.1, 0.05), reward_abs_weights=(0.25, 0, 0.125, 0, 0, 0),
             violation_penalty=200.0, random_start_prob=0.5)
VARIANTS = {'RK4, шаг 0.01 с': dict(integrator='rk4', sim_dt=0.01),
            'Эйлер, шаг 0.05 с': dict(integrator='euler', sim_dt=0.05)}
FULL_STEPS = 3_000_000


def physics_speed(cfg: EnvConfig, steps: int = 4000) -> float:
    """Шагов среды в секунду со случайными действиями — только физика, без обучения."""
    env = CraneEnv(cfg)
    env.reset(seed=0)
    rng = np.random.default_rng(0)
    start = time.perf_counter()
    for _ in range(steps):
        _, _, terminated, truncated, _ = env.step(rng.uniform(-1, 1, 2))
        if terminated or truncated:
            env.reset()
    return steps / (time.perf_counter() - start)


def measure(steps: int) -> dict:
    out = {}
    for name, v in VARIANTS.items():
        cfg = EnvConfig(**v, **FINAL)
        with tempfile.TemporaryDirectory() as tmp:
            start = time.perf_counter()
            train(cfg, seed=0, timesteps=steps, out_dir=Path(tmp), log_std_init=-1.0)
            seconds = time.perf_counter() - start
        out[name] = {'train_steps': steps, 'train_seconds': seconds,
                     'minutes_for_3M': seconds / steps * FULL_STEPS / 60,
                     'physics_steps_per_second': physics_speed(cfg)}
    return out


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description='Замер времени обучения RK4 и Эйлера')
    p.add_argument('--steps', type=int, default=200_000)
    p.add_argument('--out', default='results/timing.json')
    args = p.parse_args(argv)
    res = measure(args.steps)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=2, ensure_ascii=False))
    print()
    for name, r in res.items():
        print(f'{name:18s}  обучение {r["minutes_for_3M"]:5.1f} мин на 3 млн шагов   '
              f'физика {r["physics_steps_per_second"]:7.0f} шагов/с')
    rk, eu = res.values()
    print(f'\nЭйлер быстрее: обучение в {rk["minutes_for_3M"] / eu["minutes_for_3M"]:.1f} раза, '
          f'физика в {eu["physics_steps_per_second"] / rk["physics_steps_per_second"]:.1f} раза')


if __name__ == '__main__':
    main()
