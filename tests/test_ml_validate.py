"""Тесты скрипта подбора: таблица «настройки награды → метрики» рядом с ПД."""
import csv

import pytest

from ml.config import EnvConfig
from ml.train_ppo import train
from ml.validate import COLUMNS, format_table, main, save_csv, validate


@pytest.fixture(scope='module')
def model_dir(tmp_path_factory):
    cfg = EnvConfig(reward_weights=(3.0, 0.1, 1.0, 0.1, 1.0, 0.5), violation_penalty=200.0)
    return train(cfg, seed=0, timesteps=2048, out_dir=tmp_path_factory.mktemp('m') / 'tryX', n_envs=1)


def test_validate_rows(model_dir):
    rows = validate([model_dir], seeds=range(1000, 1002))
    assert [r['name'] for r in rows] == ['ПД', 'tryX']
    assert rows[0]['success_rate'] == 1.0                     # ПД на валидации доезжает
    assert rows[1]['reward_weights'] == [3.0, 0.1, 1.0, 0.1, 1.0, 0.5]
    assert rows[1]['violation_penalty'] == 200.0 and rows[1]['n'] == 2


def test_table_and_csv(model_dir, tmp_path):
    rows = validate([model_dir], seeds=range(1000, 1002), with_pd=False)
    table = format_table(rows)
    assert len(table.splitlines()) == 2 + len(COLUMNS) - 1      # заголовок, черта, строка на показатель
    assert 'tryX' in table and '3 0.1 1 0.1 1 0.5' in table

    path = tmp_path / 'log.csv'
    save_csv(rows, path)
    save_csv(rows, path)                                      # второй раз — дописать, без второго заголовка
    data = list(csv.DictReader(path.open(encoding='utf-8')))
    assert len(data) == 2 and list(data[0]) == list(COLUMNS)


def test_cli(model_dir, tmp_path, capsys):
    main([str(model_dir), '--n', '2', '--no-pd', '--csv', str(tmp_path / 'log.csv')])
    out = capsys.readouterr().out
    assert 'tryX' in out and 'seed 1000–1001' in out and (tmp_path / 'log.csv').exists()


def test_csv_upgrades_old_header(model_dir, tmp_path):
    path = tmp_path / 'old.csv'
    path.write_text('name,success_rate\ntry0,0\n', encoding='utf-8')     # журнал старого формата
    save_csv(validate([model_dir], seeds=range(1000, 1001), with_pd=False), path)
    data = list(csv.DictReader(path.open(encoding='utf-8')))
    assert list(data[0]) == list(COLUMNS)
    assert [d['name'] for d in data] == ['try0', 'tryX'] and data[0]['success_rate'] == '0'


def test_best_snapshot_row_is_named_with_its_run(model_dir, tmp_path):
    import shutil
    best = tmp_path / 'try12' / 'best'
    shutil.copytree(model_dir, best)
    rows = validate([best], seeds=range(1000, 1001), with_pd=False)
    assert rows[0]['name'] == 'try12/best'
    assert rows[0]['learning_rate'] == 3e-4            # в старом meta.json поля нет — значение SB3 по умолчанию
