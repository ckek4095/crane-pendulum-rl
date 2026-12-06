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
           'violation_penalty', 'random_start_prob', 'log_std_init', 'success_rate', 'settle_median', 'settle_p90', 'sway_mean_deg',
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
               'violation_penalty': train_cfg['violation_penalty'],
               'random_start_prob': train_cfg.get('random_start_prob', 0.0),
               'log_std_init': meta.get('log_std_init', 0.0)}
        row.update(summarize(evaluate(PolicyController(d), scenarios, cfg)))
        rows.append(row)
    return rows


# короткие заголовки для терминала (в CSV остаются полные имена из COLUMNS);
# веса — по порядку наблюдения: x−xT, ẋ, l−lT, l̇, θ, θ̇
HEADERS = {
    'name': 'модель', 'timesteps': 'шагов', 'reward_weights': 'w·obs²',
    'reward_abs_weights': 'u·abs(obs)', 'action_weight': 'w_a', 'violation_penalty': 'штраф',
    'random_start_prob': 'сл.старт', 'log_std_init': 'log σ₀',
    'success_rate': 'успех', 'settle_median': 'T_усп мед', 'settle_p90': 'T_усп p90',
    'sway_mean_deg': 'качка °', 'pos_err_median': 'Δx мед, м', 'return_mean': 'награда',
    'violations': 'аварии',
}
_TEXT = {'name', 'reward_weights', 'reward_abs_weights', 'violations'}   # выравнивать влево


def _cell(col: str, x) -> str:
    if x == '' or x is None:
        return ''
    if col == 'timesteps':
        return f'{x / 1e6:g}M' if x >= 1e6 else f'{x / 1e3:g}k'
    if col == 'success_rate':
        return f'{x:.0%}'
    if col in ('settle_median', 'settle_p90'):
        return '—' if x != x else f'{x:.1f} с'          # x != x — так проверяют nan
    if col in ('sway_mean_deg', 'pos_err_median'):
        return f'{x:.3f}' if x < 1 else f'{x:.2f}'
    if col == 'return_mean':
        return f'{x:.1f}'
    return _fmt(x)


def format_table(rows: list[dict]) -> str:
    """Markdown-таблица, выровненная по столбцам: читается в терминале и вставляется в отчёт."""
    cells = [[HEADERS[c] for c in COLUMNS]] + [[_cell(c, r.get(c, '')) for c in COLUMNS] for r in rows]
    widths = [max(len(row[i]) for row in cells) for i in range(len(COLUMNS))]

    def line(row):
        return '| ' + ' | '.join(v.ljust(w) if c in _TEXT else v.rjust(w)
                                 for c, v, w in zip(COLUMNS, row, widths)) + ' |'

    rule = '|' + '|'.join(('-' * (w + 2)) if c in _TEXT else ('-' * (w + 1) + ':')
                          for c, w in zip(COLUMNS, widths)) + '|'
    return '\n'.join([line(cells[0]), rule] + [line(r) for r in cells[1:]])


def save_csv(rows: list[dict], path) -> None:
    """Дописывает строки в CSV (создаёт с заголовком, если файла нет): журнал всех попыток."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    old = []
    if path.exists():                                   # журнал старого формата (меньше столбцов) —
        with path.open(newline='', encoding='utf-8') as f:   # переписываем с новым заголовком
            reader = csv.DictReader(f)
            if tuple(reader.fieldnames or ()) != COLUMNS:
                old = list(reader)
    mode = 'w' if old or not path.exists() else 'a'
    with path.open(mode, newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        if mode == 'w':
            w.writeheader()
            w.writerows({c: r.get(c, '') for c in COLUMNS} for r in old)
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
