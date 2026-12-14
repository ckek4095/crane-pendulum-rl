"""Проверка награды без обучения."""
from ml.config import EnvConfig
from ml.evaluate import PDAdapter, ZeroController
from ml.reward_check import main, score


def test_score_ranks_pd_above_doing_nothing():
    res = score({'ПД': PDAdapter(), 'ноль': ZeroController()}, EnvConfig(), seeds=range(1000, 1003))
    assert res['ПД']['return_mean'] > res['ноль']['return_mean']
    assert res['ПД']['success_rate'] == 1.0 and res['ноль']['success_rate'] == 0.0


def test_weights_change_only_the_score():
    a = score({'ПД': PDAdapter()}, EnvConfig(), seeds=range(1000, 1002))
    b = score({'ПД': PDAdapter()}, EnvConfig(reward_weights=(2, 0.2, 1, 0.2, 2, 1)), seeds=range(1000, 1002))
    assert b['ПД']['return_mean'] < a['ПД']['return_mean']      # веса вдвое больше — штраф больше
    assert a['ПД']['success_rate'] == b['ПД']['success_rate']   # а поведение то же самое


def test_cli(capsys):
    main(['--n', '2'])
    out = capsys.readouterr().out
    assert 'ПД' in out and 'ноль' in out
