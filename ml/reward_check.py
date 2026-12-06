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


def main(argv=None) -> None:
    base = EnvConfig()
    p = argparse.ArgumentParser(description='Кого награда считает лучшим (без обучения)')
    p.add_argument('models', nargs='*', help='папки обученных моделей')
    p.add_argument('--reward-weights', nargs=6, type=float, default=base.reward_weights)
    p.add_argument('--reward-abs-weights', nargs=6, type=float, default=base.reward_abs_weights)
    p.add_argument('--action-weight', type=float, default=base.action_weight)
    p.add_argument('--n', type=int, default=len(VALIDATION_SEEDS))
    args = p.parse_args(argv)

    from ml.policy import PolicyController
    cfg = EnvConfig(reward_weights=tuple(args.reward_weights),
                    reward_abs_weights=tuple(args.reward_abs_weights), action_weight=args.action_weight)
    controllers = {'ПД': PDAdapter(cfg), 'ноль': ZeroController()}
    controllers.update({Path(d).name: PolicyController(d) for d in args.models})
    seeds = range(VALIDATION_SEEDS.start, VALIDATION_SEEDS.start + args.n)
    res = score(controllers, cfg, seeds)

    print(f'\nВеса: w·obs² = {cfg.reward_weights}, u·|obs| = {cfg.reward_abs_weights}, w_a = {cfg.action_weight}')
    print(f'{len(seeds)} валидационных сценариев. Чем БОЛЬШЕ награда, тем «лучше» по мнению награды.\n')
    for name, r in sorted(res.items(), key=lambda kv: -kv[1]['return_mean']):
        print(f'  {name:12s} награда {r["return_mean"]:7.1f}   (на деле успех {r["success_rate"]:.0%})')
    best = max(res, key=lambda k: res[k]['return_mean'])
    print('\n' + ('OK: лучший по награде — ПД.' if best == 'ПД'
                  else f'ПЛОХО: награда считает лучшим «{best}», а не ПД.'))


if __name__ == '__main__':
    main()
