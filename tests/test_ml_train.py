"""Тесты задачи 6, часть 2: запуск обучения PPO (быстрые, по 1 циклу сбора опыта)."""
import dataclasses
import json

import numpy as np
from stable_baselines3 import PPO

from ml.config import EnvConfig
from ml.train_ppo import main, train


def test_train_saves_model_meta_and_progress(tmp_path):
    out = train(EnvConfig(), seed=0, timesteps=2048, out_dir=tmp_path / 'run', n_envs=1)
    assert out == tmp_path / 'run'
    assert (out / 'model.zip').exists()
    assert (out / 'progress.csv').exists()                 # кривая обучения для отчёта

    meta = json.loads((out / 'meta.json').read_text())
    assert meta['seed'] == 0 and meta['timesteps'] == 2048
    assert meta['integrator'] == 'rk4' and meta['sim_dt'] == 0.01
    assert meta['train_seconds'] > 0
    assert meta['cfg'] == json.loads(json.dumps(dataclasses.asdict(EnvConfig())))


def test_saved_model_acts(tmp_path):
    out = train(EnvConfig(), seed=0, timesteps=2048, out_dir=tmp_path, n_envs=1)
    model = PPO.load(out / 'model.zip', device='cpu')
    a, _ = model.predict(np.zeros(6, dtype=np.float32), deterministic=True)
    assert a.shape == (2,)


def test_env_gets_our_config(tmp_path):
    cfg = EnvConfig(integrator='euler', sim_dt=0.05)
    out = train(cfg, seed=0, timesteps=2048, out_dir=tmp_path, n_envs=2)
    model = PPO.load(out / 'model.zip', device='cpu')
    assert model.n_envs == 2
    assert json.loads((out / 'meta.json').read_text())['cfg']['integrator'] == 'euler'


def test_cli(tmp_path):
    main(['--seed', '1', '--integrator', 'euler', '--sim-dt', '0.05',
          '--timesteps', '2048', '--n-envs', '1', '--out', str(tmp_path / 'cli')])
    meta = json.loads((tmp_path / 'cli' / 'meta.json').read_text())
    assert meta['seed'] == 1 and meta['integrator'] == 'euler' and meta['sim_dt'] == 0.05


def test_cli_reward_flags(tmp_path):
    main(['--timesteps', '2048', '--n-envs', '1', '--out', str(tmp_path / 'r'),
          '--reward-weights', '3', '0.1', '1', '0.1', '1', '0.5',
          '--reward-abs-weights', '1', '0', '0.5', '0', '0', '0',
          '--action-weight', '0.02', '--violation-penalty', '200'])
    cfg = EnvConfig.from_dict(json.loads((tmp_path / 'r' / 'meta.json').read_text())['cfg'])
    assert cfg.reward_weights == (3.0, 0.1, 1.0, 0.1, 1.0, 0.5)
    assert cfg.reward_abs_weights == (1.0, 0.0, 0.5, 0.0, 0.0, 0.0)
    assert cfg.action_weight == 0.02 and cfg.violation_penalty == 200.0


def test_cli_defaults_match_config(tmp_path):
    main(['--timesteps', '2048', '--n-envs', '1', '--out', str(tmp_path / 'd')])
    cfg = EnvConfig.from_dict(json.loads((tmp_path / 'd' / 'meta.json').read_text())['cfg'])
    assert cfg == EnvConfig()                      # без флагов — ровно конфиг по умолчанию


def test_cli_random_start_and_exploration_noise(tmp_path):
    main(['--timesteps', '2048', '--n-envs', '1', '--out', str(tmp_path / 'n'),
          '--random-start-prob', '0.5', '--log-std-init', '-1'])
    meta = json.loads((tmp_path / 'n' / 'meta.json').read_text())
    assert meta['cfg']['random_start_prob'] == 0.5
    assert meta['log_std_init'] == -1.0
    model = PPO.load(tmp_path / 'n' / 'model.zip', device='cpu')
    std = model.policy.log_std.exp().detach().numpy()
    assert np.all(std < 0.5)                                  # шум ≈ e⁻¹ ≈ 0.37, а не 1


def test_log_std_init_default_is_zero(tmp_path):
    out = train(EnvConfig(), seed=0, timesteps=2048, out_dir=tmp_path, n_envs=1)
    assert json.loads((out / 'meta.json').read_text())['log_std_init'] == 0.0


def test_cli_obs_scale(tmp_path):
    main(['--timesteps', '2048', '--n-envs', '1', '--out', str(tmp_path / 's'),
          '--obs-scale', '10', '2.5', '5', '1', '0.1', '0.1'])
    cfg = EnvConfig.from_dict(json.loads((tmp_path / 's' / 'meta.json').read_text())['cfg'])
    assert cfg.obs_scale == (10.0, 2.5, 5.0, 1.0, 0.1, 0.1)


# ---- лучший снимок и шаг обучения (задача 6, стабилизация)

def test_train_keeps_best_snapshot(tmp_path):
    out = train(EnvConfig(), seed=0, timesteps=2048, out_dir=tmp_path, n_envs=1, eval_every=1024)
    assert (out / 'best' / 'model.zip').exists()
    assert len((out / 'snapshots.csv').read_text().strip().splitlines()) == 1 + 2   # заголовок + 2 проверки
    best_meta = json.loads((out / 'best' / 'meta.json').read_text())
    assert best_meta['seed'] == 0 and best_meta['log_std_init'] == 0.0
    assert best_meta['learning_rate'] == 3e-4


def test_no_snapshots_when_eval_every_is_zero(tmp_path):
    out = train(EnvConfig(), seed=0, timesteps=2048, out_dir=tmp_path, n_envs=1)    # по умолчанию 0 — выкл.
    assert not (out / 'best').exists() and not (out / 'snapshots.csv').exists()


def test_cli_learning_rate_and_eval_every(tmp_path):
    main(['--timesteps', '2048', '--n-envs', '1', '--out', str(tmp_path / 'lr'),
          '--learning-rate', '1e-4', '--eval-every', '1024'])
    meta = json.loads((tmp_path / 'lr' / 'meta.json').read_text())
    assert meta['learning_rate'] == 1e-4
    assert PPO.load(tmp_path / 'lr' / 'model.zip', device='cpu').learning_rate == 1e-4
    assert (tmp_path / 'lr' / 'best' / 'model.zip').exists()


def test_cli_goal_bonus(tmp_path):
    main(['--timesteps', '2048', '--n-envs', '1', '--out', str(tmp_path / 'g'), '--goal-bonus', '1'])
    cfg = EnvConfig.from_dict(json.loads((tmp_path / 'g' / 'meta.json').read_text())['cfg'])
    assert cfg.goal_bonus == 1.0


def test_cli_bell_bonus(tmp_path):
    main(['--timesteps', '2048', '--n-envs', '1', '--out', str(tmp_path / 'b'), '--bell-bonus', '1'])
    cfg = EnvConfig.from_dict(json.loads((tmp_path / 'b' / 'meta.json').read_text())['cfg'])
    assert cfg.bell_bonus == 1.0


def test_cli_bell_len_bonus(tmp_path):
    main(['--timesteps', '2048', '--n-envs', '1', '--out', str(tmp_path / 'bl'), '--bell-bonus', '1', '--bell-len-bonus', '1'])
    cfg = EnvConfig.from_dict(json.loads((tmp_path / 'bl' / 'meta.json').read_text())['cfg'])
    assert cfg.bell_bonus == 1.0 and cfg.bell_len_bonus == 1.0
