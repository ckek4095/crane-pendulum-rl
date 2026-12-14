"""Графики ML-части для отчёта и слайдов: python -m ml.plots → figures/ml_*.png.

    ml_tuning.png      — история подбора: успех и ошибка по x у ключевых попыток (results/tuning.csv)
    ml_learning.png    — успех лучшего… нет, КАЖДОГО снимка по ходу обучения финальных моделей (snapshots.csv)
    ml_test.png        — итоговое испытание: успех по условиям (results/final_test/per_model.csv)
    ml_trajectory.png  — один валидационный сценарий: как едут ПД и PPO
    ml_timing.png      — цена обучения: RK4 против Эйлера (results/timing.json)

Цвета — проверенная палитра (dataviz): у каждого регулятора свой цвет во всех графиках.
Жёлтый и бирюзовый плохо видны на белом, поэтому у столбцов есть подписи значений,
а у PPO (Эйлер) — штриховка: график читается и при печати в оттенках серого.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

FIG = Path('figures')
COLORS = {'ПД (точная масса)': '#257de0', 'ПД (номинальная масса)': '#f47230',
          'PPO (RK4)': '#00b894', 'PPO (Эйлер)': '#f2a600'}
HATCH = {'PPO (Эйлер)': '//'}
TEXT, MUTED, GRID = '#1f1f1f', '#6b6b6b', '#e6e6e6'


def _style(ax) -> None:
    ax.spines[['top', 'right']].set_visible(False)
    ax.spines[['left', 'bottom']].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=TEXT)
    ax.grid(axis='y', color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _save(fig, name: str) -> Path:
    FIG.mkdir(exist_ok=True)
    path = FIG / name
    fig.savefig(path, dpi=160, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    return path


# ---------------------------------------------------------------- история подбора

TUNING_STEPS = [   # (подпись, имя в журнале, какое по счёту вхождение: 0 — первое, -1 — последнее)
    ('try1\nисходная\nнаграда', 'try1', -1), ('try8\nновые\nвеса', 'try8', -1),
    ('try10\nнорми-\nровка', 'try10', -1), ('try13\nлучший\nснимок', 'try13/best', -1),
    ('try14\nбонус-\nступенька', 'try14/best', -1), ('try16\nколокол', 'try16/best', 0),
    ('try16\n+ трос в\nкритерии', 'try16/best', -1), ('try17\nтрос в том\nже колоколе', 'try17/best', -1),
    ('try18\nотдельный\nколокол троса', 'try18/best', -1),
]


def plot_tuning(journal='results/tuning.csv') -> Path:
    rows = list(csv.DictReader(open(journal, encoding='utf-8')))
    labels, success, err = [], [], []
    for label, name, which in TUNING_STEPS:
        found = [r for r in rows if r['name'] == name]
        if not found:
            continue
        r = found[which]
        labels.append(label)
        success.append(float(r['success_rate']) * 100)
        err.append(float(r['pos_err_median']))
    x = np.arange(len(labels))
    strict = [i for i, lbl in enumerate(labels) if 'трос' in lbl or 'try18' in lbl]
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(11.5, 6.2), sharex=True, gridspec_kw={'hspace': 0.12})
    for ax in (a1, a2):
        _style(ax)
        if strict:
            ax.axvspan(strict[0] - 0.5, len(labels) - 0.5, color='#f4f4f4', zorder=0)
    a1.bar(x, success, width=0.6, color=COLORS['PPO (RK4)'], edgecolor='white', linewidth=2)
    for xi, v in zip(x, success):
        a1.text(xi, v + 2, f'{v:.0f}%', ha='center', va='bottom', color=TEXT, fontsize=9)
    a1.set_ylim(0, 115)
    a1.set_ylabel('успешных эпизодов, %')
    a1.set_title('Подбор награды: 50 валидационных сценариев', loc='left', color=TEXT)
    if strict:
        a1.text(strict[0] - 0.4, 108, 'строгий критерий: трос тоже ±0,1 м', color=MUTED, fontsize=9)
    a2.plot(x, err, color=COLORS['ПД (точная масса)'], linewidth=2, marker='o', markersize=8,
            markeredgecolor='white', markeredgewidth=2)
    a2.set_yscale('log')
    a2.axhline(0.1, color=MUTED, linewidth=1, linestyle='--')
    a2.text(len(labels) - 0.5, 0.11, 'допуск 0,1 м', color=MUTED, fontsize=9, ha='right', va='bottom')
    a2.set_ylabel('ошибка по x в конце,\nмедиана, м (лог. шкала)')
    a2.set_xticks(x, labels, fontsize=8.5)
    return _save(fig, 'ml_tuning.png')


# ---------------------------------------------------------------- кривые обучения

def plot_learning(models='models') -> Path:
    fig, ax = plt.subplots(figsize=(9, 4.2))
    _style(ax)
    for d in sorted(Path(models).glob('final_*')):
        path = d / 'snapshots.csv'
        if not path.exists():
            continue
        group = 'PPO (RK4)' if '_rk4_' in d.name else 'PPO (Эйлер)'
        rows = list(csv.DictReader(open(path, encoding='utf-8')))
        steps = [int(r['timesteps']) / 1e6 for r in rows]
        succ = [float(r['success_rate']) * 100 for r in rows]
        ax.plot(steps, succ, color=COLORS[group], linewidth=2,
                linestyle='-' if group == 'PPO (RK4)' else '--',
                label=group if d.name.endswith('_s0') else None)
    ax.set_xlabel('шагов обучения, млн')
    ax.set_ylabel('успешных эпизодов, %\n(20 сценариев отбора)')
    ax.set_ylim(-3, 105)
    ax.set_title('Качество по ходу обучения: 3 seed × 2 интегратора (каждая линия — один запуск)',
                 loc='left', color=TEXT, fontsize=11)
    ax.legend(frameon=False, loc='lower right')
    return _save(fig, 'ml_learning.png')


# ---------------------------------------------------------------- итоговое испытание

def plot_test(per_model='results/final_test/per_model.csv') -> Path:
    from ml.final_test import CONDITION_NAMES
    rows = list(csv.DictReader(open(per_model, encoding='utf-8')))
    conditions = list(dict.fromkeys(r['condition'] for r in rows))
    groups = list(COLORS)
    width = 0.2
    fig, ax = plt.subplots(figsize=(11, 4.8))
    _style(ax)
    for j, g in enumerate(groups):
        means, stds = [], []
        for c in conditions:
            v = np.array([float(r['success_rate']) * 100 for r in rows if r['condition'] == c and r['group'] == g])
            means.append(v.mean() if v.size else np.nan)
            stds.append(v.std() if v.size > 1 else 0.0)
        xs = np.arange(len(conditions)) + (j - 1.5) * width
        ax.bar(xs, means, width=width * 0.92, color=COLORS[g], hatch=HATCH.get(g), edgecolor='white',
               linewidth=1.5, label=g + (' — среднее по 3 seed' if g.startswith('PPO') else ''))
        if any(stds):
            ax.errorbar(xs, means, yerr=stds, fmt='none', ecolor=TEXT, elinewidth=1, capsize=3)
        for x, m, s in zip(xs, means, stds):
            ax.text(x, m + s + 1.5, f'{m:.0f}', ha='center', va='bottom', fontsize=8, color=TEXT)
    ax.set_xticks(np.arange(len(conditions)), [CONDITION_NAMES[c] for c in conditions])
    ax.set_ylabel('успешных эпизодов, %')
    ax.set_ylim(0, 112)
    ax.set_title('Итоговое испытание: 200 тестовых сценариев на условие (усы — разброс по seed)',
                 loc='left', color=TEXT, fontsize=11)
    ax.legend(frameon=False, ncol=4, loc='upper center', bbox_to_anchor=(0.5, -0.1), fontsize=9)
    return _save(fig, 'ml_test.png')


# ---------------------------------------------------------------- одна траектория

def plot_trajectory(seed: int = 1002, models='models') -> Path:
    from ml.config import EnvConfig
    from ml.evaluate import PDAdapter, make_scenarios, run_episode
    from ml.final_test import NOMINAL_LOAD_MASS
    from ml.policy import PolicyController
    cfg = EnvConfig()
    scenario = make_scenarios('nominal', [seed], cfg)[0]
    runs = {'ПД (точная масса)': PDAdapter(cfg), 'ПД (номинальная масса)': PDAdapter(cfg, load_mass=NOMINAL_LOAD_MASS),
            'PPO (RK4)': PolicyController(Path(models) / 'final_rk4_s0' / 'best'),
            'PPO (Эйлер)': PolicyController(Path(models) / 'final_euler_s0' / 'best')}
    fig, axes = plt.subplots(3, 1, figsize=(9, 7), sharex=True, gridspec_kw={'hspace': 0.15})
    panels = [(0, 1, 'x − x_цели, м'), (2, 1, 'l − l_цели, м'), (4, 180 / np.pi, 'угол груза θ, °')]
    for name, c in runs.items():
        r = run_episode(c, scenario, cfg)
        for ax, (i, k, _) in zip(axes, panels):
            ax.plot(r.t, r.obs[:, i] * k, color=COLORS[name], linewidth=2,
                    linestyle='--' if name == 'PPO (Эйлер)' else '-', label=name)
    for ax, (_, _, ylabel) in zip(axes, panels):
        _style(ax)
        ax.set_ylabel(ylabel)
        ax.axhline(0, color=MUTED, linewidth=0.8)
    axes[-1].set_xlabel('время, с')
    gust = 'с порывом ветра' if scenario.gust is not None else 'без ветра'
    axes[0].set_title(f'Один сценарий (валидационный seed {seed}): груз {scenario.mass / 1000:.1f} т, '
                      f'переезд {scenario.x_target:.0f} м, трос {scenario.l0:.1f} → {scenario.l_target:.1f} м, {gust}',
                      loc='left', color=TEXT, fontsize=10)
    axes[0].legend(frameon=False, ncol=2, fontsize=9)
    return _save(fig, 'ml_trajectory.png')


# ---------------------------------------------------------------- цена обучения

def plot_timing(timing='results/timing.json') -> Path:
    data = json.loads(Path(timing).read_text())
    names = list(data)
    minutes = [data[n]['minutes_for_3M'] for n in names]
    color = [COLORS['PPO (RK4)'], COLORS['PPO (Эйлер)']]
    fig, ax = plt.subplots(figsize=(7, 2.4))
    _style(ax)
    ax.grid(axis='y', visible=False)
    ax.grid(axis='x', color=GRID)
    ax.barh(names, minutes, color=color, hatch=[None, '//'], edgecolor='white', height=0.55)
    for y, m in enumerate(minutes):
        ax.text(m + 0.2, y, f'{m:.1f} мин', va='center', color=TEXT)
    ax.invert_yaxis()
    ax.set_xlabel('время обучения на 3 млн шагов, мин (одиночный запуск, 8 сред)')
    ax.set_xlim(0, max(minutes) * 1.2)
    return _save(fig, 'ml_timing.png')


def main() -> None:
    made = []
    for fn, need in ((plot_tuning, 'results/tuning.csv'), (plot_learning, 'models'),
                     (plot_test, 'results/final_test/per_model.csv'), (plot_trajectory, 'models'),
                     (plot_timing, 'results/timing.json')):
        if Path(need).exists():
            made.append(fn())
        else:
            print(f'пропущен {fn.__name__}: нет {need}')
    for p in made:
        print('сохранён', p)


if __name__ == '__main__':
    main()
