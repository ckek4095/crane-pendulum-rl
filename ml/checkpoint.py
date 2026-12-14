"""Выбор лучшего снимка во время обучения.

Качество PPO от цикла к циклу «бродит»: try9 на 1 млн шагов совпадал с try8 (8% успеха),
а к 3 млн скатился в 0%. Сохранять только ПОСЛЕДНИЙ снимок — лотерея. Поэтому каждые
`every` шагов обучение ненадолго останавливается, текущая сеть без шума проезжает
сценарии отбора, и если она лучше всех прошлых снимков ПО НАШИМ МЕТРИКАМ (не по награде!),
она сохраняется в out_dir/best/ (model.zip + meta.json — та же раскладка, что у обычной модели,
поэтому `python -m ml.validate models/tryN/best` работает без изменений).

Сценарии отбора — свои seed 3000–3019: не валидация (1000+) и не тест (2000+).
Если выбирать снимок на валидации, то валидация перестаёт быть честной проверкой:
мы бы сами подогнали под неё результат.

Каждая проверка пишется строкой в out_dir/snapshots.csv — это кривая «качество по нашим
метрикам от числа шагов», для отчёта она нагляднее кривой награды.
"""
from __future__ import annotations

import csv
import dataclasses
import json
from pathlib import Path

import numpy as np
from stable_baselines3.common.callbacks import BaseCallback

from ml.config import EnvConfig
from ml.env import normalize_obs, to_physical_action
from ml.evaluate import evaluate, make_scenarios, summarize

SELECTION_SEEDS = range(3000, 3020)
SNAPSHOT_COLUMNS = ('timesteps', 'success_rate', 'pos_err_median', 'len_err_median', 'settle_median',
                    'sway_mean_deg', 'return_mean', 'crashes', 'is_best')


class ModelController:
    """Сеть ИЗ ПАМЯТИ как регулятор (PolicyController грузит её с диска, а тут она ещё учится)."""

    def __init__(self, model, cfg: EnvConfig):
        self.model, self.cfg = model, cfg

    def reset(self, scenario) -> None:
        pass

    def act(self, obs_phys: np.ndarray) -> np.ndarray:
        action, _ = self.model.predict(normalize_obs(obs_phys, self.cfg), deterministic=True)
        return to_physical_action(action, self.cfg)


def snapshot_key(summary: dict) -> tuple:
    """Чем больше, тем лучше: сначала доля успехов, при равенстве — меньшая ошибка (x плюс длина троса).

    Кортежи Python сравнивает по очереди: (0.10, −0.9) > (0.05, −0.1), потому что 0.10 > 0.05,
    и второе число уже не смотрится. Так «чаще доезжает» всегда важнее «чуть ближе встал».
    """
    return (summary['success_rate'], -(summary['pos_err_median'] + summary.get('len_err_median', 0.0)))


class BestSnapshot(BaseCallback):
    """Колбэк для model.learn(callback=...): проверяет снимки и хранит лучший.

    cfg   — конфиг ОБУЧЕНИЯ (из него берётся нормировка входа сети и он идёт в best/meta.json);
            физика проверки — EnvConfig() по умолчанию, как в ml.validate.
    meta  — что ещё записать в best/meta.json (seed, log_std_init, learning_rate…).
    """

    def __init__(self, cfg: EnvConfig, out_dir, every: int = 100_000,
                 seeds=SELECTION_SEEDS, meta: dict | None = None):
        super().__init__()
        self.cfg, self.every = cfg, every
        self.out_dir = Path(out_dir)
        self.seeds = list(seeds)
        self.scenarios = make_scenarios('nominal', self.seeds)
        self.meta = dict(meta or {})
        self.best_key: tuple | None = None
        self.best_step: int | None = None
        self._last_check = 0

    def _on_training_start(self) -> None:
        self.out_dir.mkdir(parents=True, exist_ok=True)
        (self.out_dir / 'snapshots.csv').unlink(missing_ok=True)   # переобучение в ту же папку — журнал заново

    # SB3 вызывает это после КАЖДОГО шага векторной среды (8 сред → +8 к num_timesteps)
    def _on_step(self) -> bool:
        if self.num_timesteps - self._last_check >= self.every:
            self._check()
        return True                                   # False остановил бы обучение

    def _on_training_end(self) -> None:
        if self.num_timesteps != self._last_check:    # последний снимок тоже участвует
            self._check()

    def _check(self) -> None:
        self._last_check = self.num_timesteps
        s = summarize(evaluate(ModelController(self.model, self.cfg), self.scenarios, EnvConfig()))
        key = snapshot_key(s)
        is_best = self.best_key is None or key > self.best_key
        if is_best:
            self.best_key, self.best_step = key, self.num_timesteps
            self._save_best(s)

        self.logger.record('snapshot/success_rate', s['success_rate'])
        self.logger.record('snapshot/pos_err_median', s['pos_err_median'])
        self.logger.record('snapshot/len_err_median', s['len_err_median'])
        self.logger.record('snapshot/best_step', self.best_step)
        self._append_row({**s, 'timesteps': self.num_timesteps,
                          'crashes': sum(s['violations'].values()), 'is_best': int(is_best)})

    def _save_best(self, s: dict) -> None:
        best = self.out_dir / 'best'
        best.mkdir(parents=True, exist_ok=True)
        self.model.save(best / 'model.zip')
        meta = {**self.meta, 'timesteps': self.num_timesteps,
                'integrator': self.cfg.integrator, 'sim_dt': self.cfg.sim_dt,
                'selection': {'seeds': [self.seeds[0], self.seeds[-1]],
                              'success_rate': s['success_rate'], 'pos_err_median': s['pos_err_median'],
                              'len_err_median': s['len_err_median']},
                'cfg': dataclasses.asdict(self.cfg)}
        (best / 'meta.json').write_text(json.dumps(meta, indent=2, ensure_ascii=False))

    def _append_row(self, row: dict) -> None:
        path = self.out_dir / 'snapshots.csv'
        new = not path.exists()
        with path.open('a', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, fieldnames=SNAPSHOT_COLUMNS)
            if new:
                w.writeheader()
            w.writerow({c: row[c] for c in SNAPSHOT_COLUMNS})
