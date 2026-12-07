"""Проверка награды БЕЗ обучения: кого эта награда считает лучшим?

    python -m ml.reward_check models/try1 models/try6
    python -m ml.reward_check models/try6 --reward-weights 1 0.1 0.5 0.1 0.1 0.05 --reward-abs-weights 1 0 0.5 0 0 0

Регуляторы (ПД, «ничего не делать», уже обученные модели) едут по валидационным сценариям,
а сумма наград считается по ПРЕДЛАГАЕМЫМ весам. Поведение регуляторов от весов не зависит,
меняется только оценка. Если награда ставит неудачника (не доехал, проехал мимо) выше ПД,
который доезжает в 100% случаев, — PPO по ней научится неудачному поведению, сколько ни учи.

Это необходимое условие хорошей награды, не достаточное: ещё надо, чтобы хорошее поведение
можно было НАЙТИ (покрытие данных, шум исследования).
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np

from ml.config import EnvConfig
from ml.evaluate import PDAdapter, VALIDATION_SEEDS, ZeroController, evaluate, make_scenarios


def score(controllers: dict, cfg: EnvConfig, seeds=VALIDATION_SEEDS) -> dict[str, dict]:
    """Для каждого регулятора: средняя сумма наград по весам из cfg и доля успехов (для справки)."""
    scenarios = make_scenarios('nominal', seeds)
    out = {}
    for name, c in controllers.items():
        rs = evaluate(c, scenarios, cfg)
        out[name] = {'return_mean': float(np.mean([r.episode_return for r in rs])),
                     'success_rate': float(np.mean([r.success for r in rs]))}
    return out


DISPLAY = {'ПД': 'ПД (регулятор напарника)', 'ноль': 'ноль (ничего не делает)'}


def _weights(w) -> str:
    return ' '.join(f'{v:g}' for v in w)


def main(argv=None) -> None:
    base = EnvConfig()
    p = argparse.ArgumentParser(description='Кого награда считает лучшим (без обучения)')
    p.add_argument('models', nargs='*', help='папки обученных моделей')
    p.add_argument('--reward-weights', nargs=6, type=float, default=base.reward_weights)
    p.add_argument('--reward-abs-weights', nargs=6, type=float, default=base.reward_abs_weights)
    p.add_argument('--action-weight', type=float, default=base.action_weight)
    p.add_argument('--goal-bonus', type=float, default=base.goal_bonus,
                   help='бонус в секунду за удержание у цели (в допуске успеха)')
    p.add_argument('--bell-bonus', type=float, default=base.bell_bonus,
                   help='«колокол»: гладкий бонус в секунду, максимальный на цели')
    p.add_argument('--bell-len-bonus', type=float, default=base.bell_len_bonus,
                   help='колокол троса: гладкий бонус в секунду за нужную длину троса')
    p.add_argument('--obs-scale', nargs=6, type=float, default=base.obs_scale,
                   help='нормировка наблюдений: веса награды применяются к НОРМИРОВАННЫМ числам')
    p.add_argument('--n', type=int, default=len(VALIDATION_SEEDS))
    args = p.parse_args(argv)

    from ml.policy import PolicyController
    cfg = EnvConfig(reward_weights=tuple(args.reward_weights),
                    reward_abs_weights=tuple(args.reward_abs_weights), action_weight=args.action_weight,
                    goal_bonus=args.goal_bonus, bell_bonus=args.bell_bonus, bell_len_bonus=args.bell_len_bonus, obs_scale=tuple(args.obs_scale))
    controllers = {'ПД': PDAdapter(cfg), 'ноль': ZeroController()}
    controllers.update({Path(d).name: PolicyController(d) for d in args.models})
    seeds = range(VALIDATION_SEEDS.start, VALIDATION_SEEDS.start + args.n)
    res = score(controllers, cfg, seeds)

    print('\nВеса награды, которые проверяем:')
    print(f'  штраф за квадрат отклонения:  {_weights(cfg.reward_weights)}')
    print(f'  штраф за модуль отклонения:   {_weights(cfg.reward_abs_weights)}')
    print(f'  штраф за величину команды:    {cfg.action_weight:g}')
    print(f'  бонус за удержание у цели:    {cfg.goal_bonus:g} в секунду '
          f'(пока ошибки по x < {cfg.goal_pos_tol:g} м, по тросу < {cfg.goal_len_tol:g} м '
          f'и угол < {math.degrees(cfg.goal_theta_tol):g}°)')
    print(f'  колокол тележки и груза:      {cfg.bell_bonus:g} в секунду на цели '
          f'(ширина {cfg.bell_width_x:g} м по x, {math.degrees(cfg.bell_width_theta):g}° по углу)')
    print(f'  колокол троса:                {cfg.bell_len_bonus:g} в секунду на цели (ширина {cfg.bell_width_l:g} м)')
    print(f'  нормировка наблюдений:        {_weights(cfg.obs_scale)}')
    print('  (порядок шести весов: отклонение тележки от цели, скорость тележки, отклонение длины троса,')
    print('   скорость лебёдки, угол отклонения груза, угловая скорость груза)')
    print(f'\n{len(seeds)} валидационных сценариев. Чем БОЛЬШЕ сумма наград, тем «лучше» регулятор по мнению награды.\n')
    width = max(len(DISPLAY.get(n, n)) for n in res)
    for name, r in sorted(res.items(), key=lambda kv: -kv[1]['return_mean']):
        print(f'  {DISPLAY.get(name, name):{width}s}   сумма наград {r["return_mean"]:7.1f}'
              f'   (на самом деле успешных эпизодов {r["success_rate"]:.0%})')
    best = max(res, key=lambda k: res[k]['return_mean'])
    print('\n' + ('ХОРОШО: награда считает лучшим ПД — того, кто действительно доезжает.' if best == 'ПД'
                  else f'ПЛОХО: награда считает лучшим «{DISPLAY.get(best, best)}», а не ПД. '
                       'Обучение по такой награде придёт к неудачному поведению.'))

if __name__ == '__main__':
    main()
