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
