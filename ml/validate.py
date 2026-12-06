"""Подбор награды: прогнать обученные модели на валидации и свести в одну таблицу с ПД.

    python -m ml.validate models/try1 models/try2
    python -m ml.validate models/try* --kind step_gust --csv results/tuning.csv

Все модели проверяются на ОДНИХ весах: физика и награда для суммы — EnvConfig() по умолчанию
(RK4, без задержки). Своя у каждой модели только нормировка наблюдений (из её meta.json).
Поэтому сумма наград сравнима между попытками, даже если учили с разными весами.
Валидация — seed 1000–1049; итоговый тест (2000+) здесь не трогаем.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from ml.config import EnvConfig
from ml.evaluate import PDAdapter, VALIDATION_SEEDS, evaluate, make_scenarios, summarize

COLUMNS = ('name', 'timesteps', 'reward_weights', 'reward_abs_weights', 'action_weight',
           'violation_penalty', 'success_rate', 'settle_median', 'settle_p90', 'sway_mean_deg',
           'pos_err_median', 'return_mean', 'violations')


def _fmt(x) -> str:
    if isinstance(x, float):
        return f'{x:.3g}'
    if isinstance(x, (list, tuple)):
        return ' '.join(f'{v:g}' for v in x)
    if isinstance(x, dict):
        return ', '.join(f'{k}: {v}' for k, v in x.items()) or '—'
    return str(x)


def validate(model_dirs, kind: str = 'nominal', seeds=VALIDATION_SEEDS, with_pd: bool = True) -> list[dict]:
    """Одна строка на регулятор: настройки награды из meta.json + сводка метрик."""
    from ml.policy import PolicyController          # torch нужен только тут; ПД-строка без него

    cfg = EnvConfig()
    scenarios = make_scenarios(kind, seeds, cfg)
    rows = []
    if with_pd:
        rows.append({'name': 'ПД', **summarize(evaluate(PDAdapter(cfg), scenarios, cfg))})
    for d in map(Path, model_dirs):
        meta = json.loads((d / 'meta.json').read_text())
        train_cfg = meta['cfg']
        row = {'name': d.name, 'timesteps': meta['timesteps'],
               'reward_weights': train_cfg['reward_weights'],
               'reward_abs_weights': train_cfg.get('reward_abs_weights', [0.0] * 6),
               'action_weight': train_cfg['action_weight'],
               'violation_penalty': train_cfg['violation_penalty']}
        row.update(summarize(evaluate(PolicyController(d), scenarios, cfg)))
        rows.append(row)
    return rows


def format_table(rows: list[dict]) -> str:
    """Markdown-таблица: читается в терминале и вставляется в отчёт как есть."""
    lines = ['| ' + ' | '.join(COLUMNS) + ' |', '|' + '---|' * len(COLUMNS)]
    for r in rows:
        lines.append('| ' + ' | '.join(_fmt(r.get(c, '')) for c in COLUMNS) + ' |')
    return '\n'.join(lines)


def save_csv(rows: list[dict], path) -> None:
    """Дописывает строки в CSV (создаёт с заголовком, если файла нет): журнал всех попыток."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    with path.open('a', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        if new:
            w.writeheader()
        for r in rows:
            w.writerow({c: _fmt(r.get(c, '')) for c in COLUMNS})


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description='Валидация обученных моделей рядом с ПД')
    p.add_argument('models', nargs='+', help='папки с model.zip и meta.json')
    p.add_argument('--kind', default='nominal', choices=['nominal', 'heavy', 'step_gust', 'double_gust'])
    p.add_argument('--n', type=int, default=len(VALIDATION_SEEDS), help='сколько валидационных сценариев')
    p.add_argument('--no-pd', action='store_true', help='не прогонять ПД')
    p.add_argument('--csv', help='дописать строки в этот CSV-журнал')
    args = p.parse_args(argv)

    seeds = range(VALIDATION_SEEDS.start, VALIDATION_SEEDS.start + args.n)
    rows = validate(args.models, args.kind, seeds, with_pd=not args.no_pd)
    print(f'\nВалидация: {args.kind}, {len(seeds)} сценариев (seed {seeds.start}–{seeds.stop - 1})\n')
    print(format_table(rows))
    if args.csv:
        save_csv(rows, args.csv)
        print(f'\nдописано в {args.csv}')


if __name__ == '__main__':
    main()
