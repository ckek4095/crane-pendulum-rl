"""Задача 7: итоговое испытание ПД и PPO на тестовых сценариях (seed 2000–2199).

    python -m ml.final_test                       # итоговый тест: 200 сценариев × 5 условий
    python -m ml.final_test --seeds validation --n 5 --out results/smoke   # проверка, что всё работает

Тест запускается ОДИН раз, после того как все настройки зафиксированы: по нему ничего
не подбирается. Поэтому повторный запуск в ту же папку требует --force.

Условия (по 200 сценариев каждое):
    nominal      — обычные условия, как при обучении;
    heavy        — тяжёлый груз 20–30 т (при обучении было 2–20 т);
    step_gust    — резкий порыв ветра «ступенька»;
    double_gust  — два порыва подряд;
    force_delay  — привод тележки отрабатывает команду с опозданием 0.1 с (при обучении задержки не было).

Регуляторы:
    ПД (точная масса)      — ПД напарника знает настоящую массу груза каждого эпизода (верхняя планка);
    ПД (номинальная масса) — ПД считает груз 10 т, как в README напарника: массу он не знает, как и PPO;
    PPO (RK4)   ×3 seed    — обучены на точной физике (RK4, шаг 0.01 с);
    PPO (Эйлер) ×3 seed    — обучены на грубой физике (Эйлер, шаг 0.05 с).
Физика испытания у всех одна — точная (RK4, 0.01 с).

Результаты:
    <out>/per_model.csv  — строка на (условие, регулятор), для PPO — каждая модель отдельно;
    <out>/summary.md     — итоговые таблицы: PPO как «среднее ± разброс по трём seed».
"""
from __future__ import annotations

import argparse
import csv
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from ml.config import EnvConfig
from ml.evaluate import TEST_SEEDS, VALIDATION_SEEDS, PDAdapter, evaluate, make_scenarios, summarize

NOMINAL_LOAD_MASS = 10_000.0                  # кг, report_params() напарника
FORCE_DELAY = 0.1                             # с

CONDITIONS = {                                # условие → (вид сценария, конфиг среды)
    'nominal': ('nominal', EnvConfig()),
    'heavy': ('heavy', EnvConfig()),
    'step_gust': ('step_gust', EnvConfig()),
    'double_gust': ('double_gust', EnvConfig()),
    'force_delay': ('nominal', EnvConfig(force_delay=FORCE_DELAY)),
}
CONDITION_NAMES = {
    'nominal': 'обычные условия',
    'heavy': 'тяжёлый груз 20–30 т',
    'step_gust': 'резкий порыв ветра',
    'double_gust': 'два порыва ветра',
    'force_delay': f'задержка привода {FORCE_DELAY:g} с',
}
PD_EXACT, PD_NOMINAL = 'ПД (точная масса)', 'ПД (номинальная масса)'
GROUP_NAMES = {'rk4': 'PPO (RK4)', 'euler': 'PPO (Эйлер)'}

METRICS = ('success_rate', 'settle_median', 'pos_err_median', 'len_err_median', 'sway_mean_deg', 'crashes')
CSV_COLUMNS = ('condition', 'group', 'model', 'n') + METRICS + ('violations',)


def find_models(models_dir) -> list[tuple[str, str, Path]]:
    """(группа, имя, папка best) для каждой финальной модели models/final_<интегратор>_s<seed>/best."""
    out = []
    order = {name: i for i, name in enumerate(GROUP_NAMES)}         # сначала RK4, потом Эйлер
    for d in sorted(Path(models_dir).glob('final_*'), key=lambda d: (order.get(d.name.split('_')[1], 9), d.name)):
        best = d / 'best'
        if not (best / 'model.zip').exists():
            continue
        integrator = json.loads((best / 'meta.json').read_text())['integrator']
        out.append((GROUP_NAMES[integrator], d.name, best))
    return out


def _job(args) -> dict:
    """Один регулятор в одном условии. Запускается в отдельном процессе."""
    condition, group, name, model_dir, seeds = args
    import torch
    torch.set_num_threads(1)                  # процессов много, сети крошечные — потоки только мешают
    kind, cfg = CONDITIONS[condition]
    if model_dir is None:
        controller = PDAdapter(cfg, load_mass=None if name == PD_EXACT else NOMINAL_LOAD_MASS)
    else:
        from ml.policy import PolicyController
        controller = PolicyController(model_dir)
    s = summarize(evaluate(controller, make_scenarios(kind, seeds, cfg), cfg))
    return {'condition': condition, 'group': group, 'model': name, **s,
            'crashes': sum(s['violations'].values())}


def run(models: list, seeds, conditions=tuple(CONDITIONS), workers: int | None = None) -> list[dict]:
    """Все регуляторы × все условия. Порядок строк: условие, затем ПД, затем модели."""
    seeds = list(seeds)
    controllers = [(PD_EXACT, PD_EXACT, None), (PD_NOMINAL, PD_NOMINAL, None)]
    controllers += [(group, name, str(path)) for group, name, path in models]
    jobs = [(c, group, name, path, seeds) for c in conditions for group, name, path in controllers]
    workers = workers or max(1, (os.cpu_count() or 2) - 2)
    if workers == 1:
        return [_job(j) for j in jobs]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(_job, jobs))


def aggregate(rows: list[dict]) -> list[dict]:
    """Строка на (условие, группа): среднее и разброс (стандартное отклонение) по моделям группы."""
    out = []
    keys = list(dict.fromkeys((r['condition'], r['group']) for r in rows))
    for condition, group in keys:
        members = [r for r in rows if r['condition'] == condition and r['group'] == group]
        agg = {'condition': condition, 'group': group, 'models': len(members)}
        for m in METRICS:
            values = np.array([r[m] for r in members], dtype=float)
            finite = values[np.isfinite(values)]
            agg[m] = float(finite.mean()) if finite.size else float('nan')
            agg[m + '_std'] = float(finite.std()) if finite.size > 1 else 0.0
        out.append(agg)
    return out


def _pm(mean: float, std: float, fmt: str, unit: str = '') -> str:
    if mean != mean:                          # nan
        return '—'
    return (fmt.format(mean) + (f' ± {fmt.format(std)}' if std else '')) + unit


def format_summary(agg: list[dict]) -> str:
    """Markdown: таблица на каждое условие, строка на регулятор (PPO — среднее ± разброс по seed)."""
    header = ('| регулятор | успешных эпизодов | время успокоения, медиана | ошибка по x, медиана '
              '| ошибка троса, медиана | качка в конце | аварий |')
    rule = '|---|--:|--:|--:|--:|--:|--:|'
    parts = []
    for condition in dict.fromkeys(a['condition'] for a in agg):
        parts += [f'### {CONDITION_NAMES[condition]}', '', header, rule]
        for a in (x for x in agg if x['condition'] == condition):
            parts.append('| ' + ' | '.join([
                a['group'] + (f' (×{a["models"]})' if a['models'] > 1 else ''),
                _pm(a['success_rate'] * 100, a['success_rate_std'] * 100, '{:.1f}', '%'),
                _pm(a['settle_median'], a['settle_median_std'], '{:.1f}', ' с'),
                _pm(a['pos_err_median'], a['pos_err_median_std'], '{:.3f}', ' м'),
                _pm(a['len_err_median'], a['len_err_median_std'], '{:.3f}', ' м'),
                _pm(a['sway_mean_deg'], a['sway_mean_deg_std'], '{:.3f}', '°'),
                _pm(a['crashes'], a['crashes_std'], '{:.1f}' if a['models'] > 1 else '{:.0f}'),
            ]) + ' |')
        parts.append('')
    return '\n'.join(parts)


def save(rows: list[dict], agg: list[dict], out_dir, seeds) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / 'per_model.csv').open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        w.writeheader()
        for r in rows:
            w.writerow({c: (json.dumps(r[c], ensure_ascii=False) if c == 'violations' else r[c]) for c in CSV_COLUMNS})
    seeds = list(seeds)
    note = (f'Сценарии: seed {seeds[0]}–{seeds[-1]} ({len(seeds)} на условие). PPO: среднее ± разброс '
            f'(стандартное отклонение) по трём обученным моделям с разными seed. Успех — тележка ближе 0.1 м '
            f'к цели, трос ближе 0.1 м к нужной длине, угол меньше 0.5° — и так до конца эпизода (40 с).\n\n')
    (out_dir / 'summary.md').write_text('# Итоговое испытание\n\n' + note + format_summary(agg), encoding='utf-8')


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description='Итоговое испытание ПД и PPO (задача 7)')
    p.add_argument('--models', default='models', help='папка с final_rk4_s*/ и final_euler_s*/')
    p.add_argument('--seeds', choices=['test', 'validation'], default='test')
    p.add_argument('--n', type=int, help='сколько сценариев на условие (по умолчанию — все)')
    p.add_argument('--out', default='results/final_test')
    p.add_argument('--workers', type=int, help='сколько процессов (по умолчанию ядра − 2)')
    p.add_argument('--force', action='store_true', help='перезаписать уже существующий результат')
    args = p.parse_args(argv)

    seeds = TEST_SEEDS if args.seeds == 'test' else VALIDATION_SEEDS
    if args.n:
        seeds = range(seeds.start, seeds.start + args.n)
    out = Path(args.out)
    if (out / 'summary.md').exists() and not args.force:
        raise SystemExit(f'{out}/summary.md уже есть. Итоговый тест запускают один раз; '
                         f'перезапуск только осознанно, с --force.')
    models = find_models(args.models)
    if not models:
        raise SystemExit(f'в {args.models} нет финальных моделей final_*/best')

    print(f'Регуляторов: 2 ПД + {len(models)} PPO; условий: {len(CONDITIONS)}; '
          f'сценариев на условие: {len(seeds)} (seed {seeds.start}–{seeds.stop - 1}). Считаю…')
    rows = run(models, seeds, workers=args.workers)
    agg = aggregate(rows)
    save(rows, agg, out, seeds)
    print('\n' + format_summary(agg))
    print(f'Сохранено: {out}/summary.md и {out}/per_model.csv')


if __name__ == '__main__':
    main()
