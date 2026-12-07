"""Подбор награды: прогнать обученные модели на валидации и свести в одну таблицу с ПД.

    python -m ml.validate models/try1 models/try2
    python -m ml.validate models/try* --kind step_gust --csv results/tuning.csv

Все модели проверяются на ОДНИХ весах: физика и награда для суммы — EnvConfig() по умолчанию
(RK4, без задержки). Своя у каждой модели только нормировка наблюдений (из её meta.json).
Поэтому сумма наград сравнима между попытками, даже если учили с разными весами.
Валидация — seed 1000–1049; итоговый тест (2000+) здесь не трогаем.
Лучший снимок обучения лежит в models/tryN/best — его проверяют так же: python -m ml.validate models/tryN/best
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

from ml.config import EnvConfig
from ml.evaluate import PDAdapter, VALIDATION_SEEDS, evaluate, make_scenarios, summarize

COLUMNS = ('name', 'timesteps', 'reward_weights', 'reward_abs_weights', 'action_weight',
           'violation_penalty', 'goal_bonus', 'bell_bonus', 'bell_len_bonus', 'random_start_prob', 'log_std_init', 'learning_rate', 'success_rate', 'settle_median', 'settle_p90', 'sway_mean_deg',
           'pos_err_median', 'len_err_median', 'return_mean', 'violations')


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
        name = f'{d.parent.name}/{d.name}' if d.name == 'best' else d.name   # models/try12/best → try12/best
        row = {'name': name, 'timesteps': meta['timesteps'],
               'reward_weights': train_cfg['reward_weights'],
               'reward_abs_weights': train_cfg.get('reward_abs_weights', [0.0] * 6),
               'action_weight': train_cfg['action_weight'],
               'violation_penalty': train_cfg['violation_penalty'],
               'goal_bonus': train_cfg.get('goal_bonus', 0.0),
               'bell_bonus': train_cfg.get('bell_bonus', 0.0),
               'bell_len_bonus': train_cfg.get('bell_len_bonus', 0.0),
               'random_start_prob': train_cfg.get('random_start_prob', 0.0),
               'log_std_init': meta.get('log_std_init', 0.0),
               'learning_rate': meta.get('learning_rate', 3e-4)}           # 3e-4 — по умолчанию в SB3
        row.update(summarize(evaluate(PolicyController(d), scenarios, cfg)))
        rows.append(row)
    return rows


# Таблица для терминала «повёрнута»: модели — столбцы, показатели — строки. Так у каждого
# показателя помещается полное название без сокращений. В CSV остаются имена из COLUMNS.
LABELS = {
    'timesteps': 'шагов обучения (у best — шаг, на котором сохранён снимок)',
    'reward_weights': 'веса штрафа за КВАДРАТ отклонения (6 чисел, порядок ниже)',
    'reward_abs_weights': 'веса штрафа за МОДУЛЬ отклонения (6 чисел, порядок ниже)',
    'action_weight': 'вес штрафа за величину команды',
    'violation_penalty': 'штраф за аварию',
    'goal_bonus': 'бонус в секунду за удержание у цели',
    'bell_bonus': 'колокол тележки и груза: бонус в секунду на цели',
    'bell_len_bonus': 'колокол троса: бонус в секунду на нужной длине',
    'random_start_prob': 'доля обучающих эпизодов со случайным стартом',
    'log_std_init': 'начальный шум исследования σ',
    'learning_rate': 'шаг обучения (learning rate)',
    'success_rate': 'успешных эпизодов (доехал, выставил трос, успокоился)',
    'settle_median': 'время успокоения, медиана по успешным',
    'settle_p90': 'время успокоения, за которое успокоились 90% успешных',
    'sway_mean_deg': 'качка груза за последние 5 с, в среднем',
    'pos_err_median': 'ошибка по x в конце эпизода, медиана',
    'len_err_median': 'ошибка длины троса в конце эпизода, медиана',
    'return_mean': 'средняя сумма наград (общие веса; ближе к нулю — лучше)',
    'violations': 'аварии: причина — сколько раз',
}
WEIGHTS_ORDER = ('Порядок шести весов: отклонение тележки от цели x − x_цели, скорость тележки, '
                 'отклонение длины троса l − l_цели, скорость лебёдки, угол отклонения груза, '
                 'угловая скорость груза.')
VIOLATION_NAMES = {'cart speed': 'превышена скорость тележки', 'cable length': 'трос вышел за пределы длины'}
KIND_NAMES = {'nominal': 'обычные условия', 'heavy': 'тяжёлый груз',
              'step_gust': 'резкий порыв ветра (ступенька)', 'double_gust': 'два порыва ветра подряд'}


def _cell(col: str, x) -> str:
    if x == '' or x is None:
        return '—'                                       # у ПД нет настроек обучения
    if col == 'timesteps':
        return f'{int(x):,}'.replace(',', ' ')           # 3 000 000
    if col == 'success_rate':
        return f'{x:.0%}'
    if col in ('settle_median', 'settle_p90'):
        return 'не успокоился' if x != x else f'{x:.1f} с'   # x != x — так проверяют nan
    if col == 'sway_mean_deg':
        return f'{x:.3f}°' if x < 1 else f'{x:.2f}°'
    if col in ('pos_err_median', 'len_err_median'):
        return f'{x:.3f} м' if x < 1 else f'{x:.2f} м'
    if col == 'return_mean':
        return f'{x:.1f}'
    if col == 'log_std_init':
        return f'{math.exp(x):.2f} (ln σ = {x:g})'
    if col == 'random_start_prob':
        return f'{x:.0%}'
    if col == 'violations':
        return ', '.join(f'{VIOLATION_NAMES.get(k, k)} — {v}' for k, v in x.items()) or 'нет'
    return _fmt(x)


def format_table(rows: list[dict]) -> str:
    """Markdown-таблица: столбец на модель, строка на показатель. Читается в терминале и идёт в отчёт."""
    metrics = [c for c in COLUMNS if c != 'name']
    cells = [['показатель'] + [str(r['name']) for r in rows]]
    cells += [[LABELS[c]] + [_cell(c, r.get(c, '')) for r in rows] for c in metrics]
    widths = [max(len(row[i]) for row in cells) for i in range(len(cells[0]))]

    def line(row):
        return '| ' + ' | '.join(v.ljust(w) if i == 0 else v.rjust(w)
                                 for i, (v, w) in enumerate(zip(row, widths))) + ' |'

    rule = '|' + '|'.join(('-' * (w + 2)) if i == 0 else ('-' * (w + 1) + ':')
                          for i, w in enumerate(widths)) + '|'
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
    print(f'\nПроверка на валидационных сценариях: {KIND_NAMES[args.kind]}, '
          f'{len(seeds)} сценариев (seed {seeds.start}–{seeds.stop - 1})\n')
    print(format_table(rows))
    print(f'\n{WEIGHTS_ORDER}')
    if args.csv:
        save_csv(rows, args.csv)
        print(f'\nСтроки дописаны в журнал {args.csv}')


if __name__ == '__main__':
    main()
