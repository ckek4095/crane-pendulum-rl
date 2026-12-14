"""Понятный вывод обучения в консоль: русские названия вместо сокращений SB3.

stable-baselines3 печатает таблицу с ключами вроде rollout/ep_rew_mean или train/approx_kl.
Здесь каждая строка подписана словами (с единицами и подсказкой, что считать хорошим).
В progress.csv остаются ИСХОДНЫЕ ключи SB3 — по ним строятся графики, и их понимают
чужие инструменты и документация.
"""
from __future__ import annotations

import numbers
import sys
from pathlib import Path

from stable_baselines3.common.logger import KVWriter, Logger, make_output_format

SECTIONS = {
    'time': 'Ход обучения',
    'rollout': 'Эпизоды обучения (среднее по последним 100, с шумом исследования)',
    'snapshot': 'Проверка текущей сети без шума на сценариях отбора',
    'train': 'Последнее обновление сети',
}

LABELS = {
    'time/total_timesteps': 'всего шагов среды (одно решение регулятора = 1 шаг)',
    'time/iterations': 'циклов «собрать опыт → обновить сеть»',
    'time/time_elapsed': 'прошло времени',
    'time/fps': 'скорость, шагов среды в секунду',

    'rollout/ep_len_mean': 'длина эпизода, шагов (800 = все 40 с без аварии)',
    'rollout/ep_rew_mean': 'сумма наград за эпизод (чем ближе к нулю, тем лучше)',

    'snapshot/success_rate': 'доля успешных эпизодов (доехал, выставил трос, успокоился)',
    'snapshot/pos_err_median': 'ошибка по x в конце эпизода, медиана',
    'snapshot/len_err_median': 'ошибка длины троса в конце эпизода, медиана',
    'snapshot/best_step': 'на каком шаге был лучший снимок',

    'train/learning_rate': 'шаг обучения (learning rate)',
    'train/n_updates': 'сколько раз сеть обновлялась всего',
    'train/std': 'шум исследования σ (средний по двум командам)',
    'train/approx_kl': 'насколько изменилась стратегия за обновление (≈ KL; > 0.05 — резко)',
    'train/clip_fraction': 'доля опыта, где сработал ограничитель изменения стратегии',
    'train/clip_range': 'ограничитель изменения стратегии (clip)',
    'train/explained_variance': 'как критик предсказывает будущие награды (1 — идеально, 0 — никак)',
    'train/value_loss': 'ошибка критика (предсказание будущей суммы наград)',
    'train/policy_gradient_loss': 'ошибка актёра (того, кто выбирает действие)',
    'train/entropy_loss': 'минус энтропия: чем больше, тем меньше случайности в действиях',
    'train/loss': 'общая ошибка (актёр + критик + энтропия)',
}


def _value(key: str, v) -> str:
    if key == 'snapshot/success_rate':
        return f'{v:.0%}'
    if key in ('snapshot/pos_err_median', 'snapshot/len_err_median'):
        return f'{v:.2f} м'
    if key == 'time/time_elapsed':
        m, s = divmod(int(v), 60)
        return f'{m} мин {s:02d} с' if m else f'{s} с'
    if isinstance(v, numbers.Integral) or (isinstance(v, numbers.Real) and float(v).is_integer() and abs(v) >= 1):
        return f'{int(v):,}'.replace(',', ' ')          # 3 000 000 — разряды пробелом
    if isinstance(v, numbers.Real):                     # и float, и numpy-числа (np.float32 — не float!)
        return f'{float(v):.3g}'
    return str(v)


class ReadableConsole(KVWriter):
    """Печатает то же, что SB3 'stdout', но по-русски и без сокращений."""

    def __init__(self, stream=None):
        self.stream = stream or sys.stdout

    def write(self, key_values: dict, key_excluded: dict, step: int = 0) -> None:
        groups: dict[str, list[tuple[str, str]]] = {}
        order_of = {k: i for i, k in enumerate(LABELS)}           # строки — в порядке словаря LABELS
        for key, v in sorted(key_values.items(), key=lambda kv: order_of.get(kv[0], len(order_of))):
            excluded = key_excluded.get(key)
            if excluded is not None and ('stdout' in excluded or 'log' in excluded):
                continue
            section = key.split('/')[0] if '/' in key else ''
            groups.setdefault(section, []).append((LABELS.get(key, key), _value(key, v)))

        order = [s for s in SECTIONS if s in groups] + [s for s in groups if s not in SECTIONS]
        lw = max((len(lbl) for rows in groups.values() for lbl, _ in rows), default=10)
        vw = max((len(val) for rows in groups.values() for _, val in rows), default=5)
        width = lw + vw + 5
        out = ['─' * width]
        for s in order:
            out.append(SECTIONS.get(s, s))
            out += [f'  {lbl:<{lw}} │ {val:>{vw}}' for lbl, val in groups[s]]
        out.append('─' * width)
        self.stream.write('\n'.join(out) + '\n')
        self.stream.flush()

    def close(self) -> None:
        pass


def make_logger(out_dir) -> Logger:
    """Логгер для model.set_logger: понятная таблица в консоль + progress.csv с ключами SB3."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    return Logger(str(out_dir), [ReadableConsole(), make_output_format('csv', str(out_dir))])
