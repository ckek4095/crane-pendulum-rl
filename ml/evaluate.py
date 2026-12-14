"""Общий код оценки регуляторов: прогон эпизода, метрики, сводка.

Любой регулятор (нулевой, ПД напарника, обученная PPO) оценивается одним и тем же кодом
через одну и ту же среду CraneEnv. Так сравнение честное: одинаковая физика, одинаковые
сценарии, одинаковые пределы и одинаковые метрики.

Протокол регулятора (утиная типизация, наследовать ничего не нужно):
    reset(scenario) -> None          — начало эпизода; можно подсмотреть сценарий (ПД так делает)
    act(obs_phys)  -> [Fx, ul]        — команда в СИ (Н, м/с²) по наблюдению в СИ
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Iterable, Protocol

import numpy as np

from control.pd import PDController
from crane.params import CraneParams
from ml.config import EnvConfig
from ml.env import CraneEnv, to_normalized_action, to_physical_action
from ml.scenarios import Scenario, sample_test_scenario

VALIDATION_SEEDS = range(1000, 1050)   # подбор настроек (задача 6)
TEST_SEEDS = range(2000, 2200)         # итоговый тест, запускаем один раз (задача 7)


class Controller(Protocol):
    def reset(self, scenario: Scenario) -> None: ...
    def act(self, obs_phys: np.ndarray) -> np.ndarray: ...


class ZeroController:
    """Ничего не делает. Нижняя планка: всё, что хуже него, — хуже бездействия."""

    def reset(self, scenario: Scenario) -> None:
        pass

    def act(self, obs_phys: np.ndarray) -> np.ndarray:
        return np.zeros(2)


class PDAdapter:
    """ПД напарника (control/pd.py) под наш протокол.

    ПД зависит от сценария (масса груза и целевая длина троса входят в коэффициенты),
    поэтому он создаётся заново в каждом reset. load_mass=None — ПД знает настоящую массу
    (нечестное преимущество: PPO массу не знает); load_mass=10000 — номинальная масса,
    как задумано в README напарника. Пределы привода передаются ему те же,
    что проверяет среда, чтобы он сам себя ограничивал, а не врезался в них.
    """

    def __init__(self, cfg: EnvConfig = EnvConfig(), load_mass: float | None = None, **pd_kwargs):
        self.cfg = cfg
        self.load_mass = load_mass        # None — ПД знает настоящую массу груза; число — считает массу такой
        self.pd_kwargs = pd_kwargs
        self.pd: PDController | None = None

    def reset(self, scenario: Scenario) -> None:
        cfg = self.cfg
        params = CraneParams(
            cart_mass=cfg.cart_mass, length=scenario.l_target,
            load_mass=scenario.mass if self.load_mass is None else self.load_mass,
            gravity=cfg.gravity, max_force=cfg.f_max, max_cart_speed=cfg.v_max,
            max_hoist_speed=cfg.hoist_speed_max, max_hoist_acceleration=cfg.hoist_acc_max,
            min_length=cfg.l_min, max_length=cfg.l_max,
        )
        self.pd = PDController(params, scenario.x_target, scenario.l_target, **self.pd_kwargs)
        self.pd.reset()

    def act(self, obs_phys: np.ndarray) -> np.ndarray:
        return self.pd.act(obs_phys)


# ---------------------------------------------------------------- метрики

def settling_time(t, obs, pos_tol: float = EnvConfig.goal_pos_tol,
                  theta_tol: float = EnvConfig.goal_theta_tol,
                  len_tol: float = EnvConfig.goal_len_tol) -> float:
    """Первый момент, начиная с которого ДО КОНЦА |x − x_T| < pos_tol, |l − l_T| < len_tol и |θ| < theta_tol.

    Трос добавлен в критерий после try16: тот ставил тележку точно, а трос оставлял на 1 м от цели.

    nan, если в конце эпизода условие не выполнено (так и не успокоился).
    Допуски по умолчанию — из EnvConfig, те же, что у бонуса за удержание у цели.
    """
    t, obs = np.asarray(t), np.asarray(obs)
    ok = (np.abs(obs[:, 0]) < pos_tol) & (np.abs(obs[:, 2]) < len_tol) & (np.abs(obs[:, 4]) < theta_tol)
    if not ok[-1]:
        return float('nan')
    bad = np.flatnonzero(~ok)                # индексы моментов, где условие нарушено
    return float(t[0] if bad.size == 0 else t[bad[-1] + 1])


def residual_sway(t, obs, window: float = 5.0) -> float:
    """Максимальный |θ| за последние window секунд, рад: «качается ли груз в конце»."""
    t, obs = np.asarray(t), np.asarray(obs)
    tail = t >= t[-1] - window
    return float(np.max(np.abs(obs[tail, 4])))


# ---------------------------------------------------------------- прогон

@dataclass
class EpisodeResult:
    scenario: Scenario
    t: np.ndarray               # (N+1,)   моменты наблюдений, с
    obs: np.ndarray             # (N+1, 6) наблюдения в СИ: x−xT, ẋ, l−lT, l̇, θ, θ̇
    actions: np.ndarray         # (N, 2)   применённые команды в СИ: Fx (Н), ul (м/с²) до ограничения лебёдки
    episode_return: float       # сумма наград — то, что максимизирует PPO
    terminated: bool
    violation: str | None
    settle_time: float          # с; nan, если не успокоился или авария
    residual_sway: float        # рад
    final_pos_error: float      # м
    final_len_error: float      # м: |l − l_T| в конце
    success: bool               # без аварии и успокоился


def run_episode(controller: Controller, scenario: Scenario, cfg: EnvConfig = EnvConfig()) -> EpisodeResult:
    env = CraneEnv(cfg)
    _, info = env.reset(options={'scenario': scenario})
    controller.reset(scenario)

    ts, obs, actions = [info['t']], [info['obs_phys']], []
    total, terminated = 0.0, False
    while True:
        command = np.asarray(controller.act(info['obs_phys']), dtype=float)
        a = np.clip(to_normalized_action(command, cfg), -1.0, 1.0)
        _, r, terminated, truncated, info = env.step(a)
        actions.append(to_physical_action(a, cfg))
        ts.append(info['t'])
        obs.append(info['obs_phys'])
        total += r
        if terminated or truncated:
            break

    t, obs = np.array(ts), np.array(obs)
    settle = float('nan') if terminated else settling_time(t, obs)
    return EpisodeResult(
        scenario=scenario, t=t, obs=obs, actions=np.array(actions), episode_return=total,
        terminated=bool(terminated), violation=info['violation'], settle_time=settle,
        residual_sway=residual_sway(t, obs), final_pos_error=float(abs(obs[-1, 0])),
        final_len_error=float(abs(obs[-1, 2])),
        success=bool(not terminated and np.isfinite(settle)),
    )


def evaluate(controller: Controller, scenarios: Iterable[Scenario], cfg: EnvConfig = EnvConfig()) -> list[EpisodeResult]:
    return [run_episode(controller, s, cfg) for s in scenarios]


def make_scenarios(kind: str, seeds: Iterable[int], cfg: EnvConfig = EnvConfig()) -> list[Scenario]:
    """Один сценарий на seed. Тот же seed → тот же сценарий, у любого регулятора."""
    return [sample_test_scenario(np.random.default_rng(seed), cfg, kind) for seed in seeds]


# ---------------------------------------------------------------- сводка

def summarize(results: list[EpisodeResult]) -> dict:
    """Сводка по набору эпизодов. Время успокоения — только по успешным, раскачка — по всем без аварий."""
    settle = np.array([r.settle_time for r in results if r.success])
    sway = np.array([r.residual_sway for r in results if not r.terminated])
    nan = float('nan')
    return {
        'n': len(results),
        'success_rate': float(np.mean([r.success for r in results])),
        'settle_median': float(np.median(settle)) if settle.size else nan,
        'settle_p90': float(np.percentile(settle, 90)) if settle.size else nan,
        'sway_mean_deg': float(np.degrees(sway.mean())) if sway.size else nan,
        'pos_err_median': float(np.median([r.final_pos_error for r in results])),
        'len_err_median': float(np.median([r.final_len_error for r in results])),
        'return_mean': float(np.mean([r.episode_return for r in results])),
        'violations': dict(Counter(r.violation for r in results if r.violation)),
    }
