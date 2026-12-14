import numpy as np
import pytest

from ml.config import EnvConfig
from ml.scenarios import sample_test_scenario, sample_training_scenario


def test_training_ranges_and_gust_end():
    cfg, rng = EnvConfig(), np.random.default_rng(0)
    for _ in range(1000):
        s = sample_training_scenario(rng, cfg)
        assert 2000 <= s.mass <= 20000 and 10 <= s.x_target <= 40
        assert 6 <= s.l0 <= 20 and 6 <= s.l_target <= 20
        assert s.gust is None or s.gust.end_time <= cfg.episode_time - 10


@pytest.mark.parametrize('kind', ['nominal', 'heavy', 'step_gust', 'double_gust'])
def test_test_scenarios(kind):
    cfg, rng = EnvConfig(), np.random.default_rng(1)
    for _ in range(200):
        s = sample_test_scenario(rng, cfg, kind)
        assert s.gust is None or s.gust.end_time <= cfg.episode_time - 10
        if kind == 'heavy':
            assert 20000 <= s.mass <= 30000
        if kind in ('step_gust', 'double_gust'):
            assert s.gust is not None


def test_same_seed_same_scenario():
    cfg = EnvConfig()
    a = sample_training_scenario(np.random.default_rng(5), cfg)
    b = sample_training_scenario(np.random.default_rng(5), cfg)
    assert a == b


def test_unknown_kind_raises():
    with pytest.raises(ValueError):
        sample_test_scenario(np.random.default_rng(0), EnvConfig(), 'tornado')


# ---------------------------------------------------------------- случайный старт (только обучение)

from ml.scenarios import START_ANGLE, START_OMEGA, START_PAST, START_SPEED, Scenario


def test_scenario_starts_at_rest_by_default():
    s = Scenario(1e4, 20.0, 10.0, 10.0, None)                  # старый вызов работает как раньше
    assert (s.x0, s.v0, s.theta0, s.omega0) == (0, 0, 0, 0)


def test_no_random_start_by_default():
    rng = np.random.default_rng(0)
    for _ in range(200):
        s = sample_training_scenario(rng, EnvConfig())
        assert (s.x0, s.v0, s.theta0, s.omega0) == (0, 0, 0, 0)


def test_random_start_ranges_and_past_target():
    cfg, rng = EnvConfig(random_start_prob=1.0), np.random.default_rng(0)
    ss = [sample_training_scenario(rng, cfg) for _ in range(500)]
    for s in ss:
        assert 0 <= s.x0 <= s.x_target + START_PAST
        assert abs(s.v0) <= START_SPEED and abs(s.theta0) <= START_ANGLE and abs(s.omega0) <= START_OMEGA
    assert any(s.x0 > s.x_target for s in ss)                 # бывает «уже проехал цель»
    assert any(s.v0 < 0 for s in ss)                          # бывает «едет назад»


def test_random_start_probability():
    cfg, rng = EnvConfig(random_start_prob=0.5), np.random.default_rng(0)
    moved = np.mean([sample_training_scenario(rng, cfg).v0 != 0 for _ in range(2000)])
    assert 0.45 < moved < 0.55


def test_random_start_keeps_load_target_and_wind():
    a = sample_training_scenario(np.random.default_rng(3), EnvConfig())
    b = sample_training_scenario(np.random.default_rng(3), EnvConfig(random_start_prob=1.0))
    assert (a.mass, a.x_target, a.l0, a.l_target, a.gust) == (b.mass, b.x_target, b.l0, b.l_target, b.gust)


@pytest.mark.parametrize('kind', ['nominal', 'heavy', 'step_gust', 'double_gust'])
def test_test_scenarios_always_start_at_rest(kind):
    cfg, rng = EnvConfig(random_start_prob=1.0), np.random.default_rng(0)
    for _ in range(100):
        s = sample_test_scenario(rng, cfg, kind)
        assert (s.x0, s.v0, s.theta0, s.omega0) == (0, 0, 0, 0)
