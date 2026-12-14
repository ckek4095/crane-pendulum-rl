"""Колбэк лучшего снимка: проверяет сеть по нашим метрикам и хранит лучшую в best/."""
import csv
import json

import numpy as np
import pytest
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env

from ml.checkpoint import SELECTION_SEEDS, BestSnapshot, ModelController, snapshot_key
from ml.config import EnvConfig
from ml.env import CraneEnv
from ml.evaluate import TEST_SEEDS, VALIDATION_SEEDS


def test_selection_seeds_do_not_overlap_validation_and_test():
    assert not set(SELECTION_SEEDS) & set(VALIDATION_SEEDS)
    assert not set(SELECTION_SEEDS) & set(TEST_SEEDS)


def test_success_beats_position_error():
    rare_success = {'success_rate': 0.10, 'pos_err_median': 0.9}
    close_but_never = {'success_rate': 0.05, 'pos_err_median': 0.1}
    assert snapshot_key(rare_success) > snapshot_key(close_but_never)
    closer = {'success_rate': 0.10, 'pos_err_median': 0.5}
    assert snapshot_key(closer) > snapshot_key(rare_success)      # при равном успехе — кто ближе
    rope_off = {'success_rate': 0.10, 'pos_err_median': 0.5, 'len_err_median': 1.0}
    assert snapshot_key(closer) > snapshot_key(rope_off)          # и трос тоже считается


@pytest.fixture(scope='module')
def trained(tmp_path_factory):
    out = tmp_path_factory.mktemp('run')
    cfg = EnvConfig(obs_scale=(10.0, 2.5, 5.0, 1.0, 0.1, 0.1))
    env = make_vec_env(CraneEnv, n_envs=1, seed=0, env_kwargs={'cfg': cfg})
    model = PPO('MlpPolicy', env, n_steps=1024, batch_size=256, seed=0, device='cpu')
    cb = BestSnapshot(cfg, out, every=1024, seeds=range(3000, 3002), meta={'seed': 0})
    model.learn(total_timesteps=2048, callback=cb)
    return out, cfg, cb


def test_snapshots_csv_has_a_row_per_check(trained):
    out, _, cb = trained
    rows = list(csv.DictReader((out / 'snapshots.csv').open(encoding='utf-8')))
    assert [int(r['timesteps']) for r in rows] == [1024, 2048]
    assert sum(int(r['is_best']) for r in rows) >= 1
    assert cb.best_step in (1024, 2048)


def test_best_folder_works_like_a_normal_model(trained):
    from ml.policy import PolicyController
    out, cfg, cb = trained
    meta = json.loads((out / 'best' / 'meta.json').read_text())
    assert meta['timesteps'] == cb.best_step and meta['seed'] == 0
    assert meta['selection']['seeds'] == [3000, 3001]
    assert EnvConfig.from_dict(meta['cfg']) == cfg                     # нормировка — от обучения
    pc = PolicyController(out / 'best')
    assert pc.cfg == cfg and pc.act(np.array([1.0, 0, 0, 0, 0, 0])).shape == (2,)


def test_model_controller_matches_policy_controller(trained):
    from ml.policy import PolicyController
    out, cfg, _ = trained
    pc = PolicyController(out / 'best')
    mc = ModelController(pc.model, cfg)
    obs = np.array([-3.0, 0.2, 1.0, 0.0, 0.01, 0.0])
    assert (mc.act(obs) == pc.act(obs)).all()


def test_retraining_restarts_the_log(tmp_path):
    env = make_vec_env(CraneEnv, n_envs=1, seed=0)
    model = PPO('MlpPolicy', env, n_steps=1024, batch_size=256, seed=0, device='cpu')
    (tmp_path / 'snapshots.csv').write_text('мусор от прошлого запуска\n')
    model.learn(total_timesteps=1024, callback=BestSnapshot(EnvConfig(), tmp_path, every=1024, seeds=[3000]))
    rows = list(csv.DictReader((tmp_path / 'snapshots.csv').open(encoding='utf-8')))
    assert len(rows) == 1 and rows[0]['timesteps'] == '1024'


def test_console_formats_numpy_numbers():
    from ml.console_log import _value
    assert _value('train/approx_kl', np.float32(0.006336052)) == '0.00634'     # np.float32 — не float
    assert _value('time/total_timesteps', np.int64(3014656)) == '3 014 656'
