"""Итоговое испытание (задача 7): тесты на валидационных seed, тестовые не трогаем."""
import pytest

from ml.config import EnvConfig
from ml.final_test import (CONDITIONS, PD_EXACT, PD_NOMINAL, aggregate, find_models, format_summary,
                           main, run)
from ml.train_ppo import train


@pytest.fixture(scope='module')
def models_dir(tmp_path_factory):
    root = tmp_path_factory.mktemp('models')
    for name, cfg in (('final_rk4_s0', EnvConfig()), ('final_rk4_s1', EnvConfig()),
                      ('final_euler_s0', EnvConfig(integrator='euler', sim_dt=0.05))):
        train(cfg, seed=0, timesteps=2048, out_dir=root / name / 'best', n_envs=1)
    (root / 'try99').mkdir()                                   # не финальная — не берётся
    return root


def test_find_models_groups_by_integrator(models_dir):
    found = find_models(models_dir)
    assert [(g, n) for g, n, _ in found] == [('PPO (RK4)', 'final_rk4_s0'), ('PPO (RK4)', 'final_rk4_s1'),
                                            ('PPO (Эйлер)', 'final_euler_s0')]


def test_force_delay_condition_really_delays():
    assert CONDITIONS['force_delay'][1].force_delay > 0
    assert all(cfg.force_delay == 0 for k, (_, cfg) in CONDITIONS.items() if k != 'force_delay')


def test_run_and_aggregate(models_dir):
    rows = run(find_models(models_dir), seeds=range(1000, 1002), conditions=('nominal',), workers=1)
    assert [r['model'] for r in rows] == [PD_EXACT, PD_NOMINAL, 'final_rk4_s0', 'final_rk4_s1', 'final_euler_s0']
    assert rows[0]['success_rate'] == 1.0                      # ПД с точной массой на валидации доезжает
    agg = aggregate(rows)
    rk4 = next(a for a in agg if a['group'] == 'PPO (RK4)')
    assert rk4['models'] == 2
    pair = [r['success_rate'] for r in rows if r['group'] == 'PPO (RK4)']
    assert rk4['success_rate'] == pytest.approx(sum(pair) / 2)
    table = format_summary(agg)
    assert 'обычные условия' in table and 'PPO (RK4) (×2)' in table and PD_NOMINAL in table


def test_cli_refuses_to_overwrite(models_dir, tmp_path):
    args = ['--models', str(models_dir), '--seeds', 'validation', '--n', '1', '--workers', '2',
            '--out', str(tmp_path / 'r')]
    main(args)
    assert (tmp_path / 'r' / 'summary.md').exists() and (tmp_path / 'r' / 'per_model.csv').exists()
    with pytest.raises(SystemExit):
        main(args)                                              # тест — один раз
    main(args + ['--force'])
