import numpy as np
import pytest

from ml.wind import CosGust, DoubleGust, StepGust, wind_force


def test_wind_force_value():
    assert wind_force(15.0) == pytest.approx(0.5 * 1.2 * 1.2 * 15.7 * 225)   # ≈ 2543 Н


def test_wind_force_is_odd():
    assert wind_force(-10.0) == pytest.approx(-wind_force(10.0))


def test_cos_gust_shape():
    g = CosGust(t0=5, duration=4, peak=12)
    assert g(4.9) == 0 and g(7.0) == pytest.approx(12) and g(9.1) == 0
    assert g.end_time == 9


@pytest.mark.parametrize('gust', [
    StepGust(t0=5, duration=6, peak=10, ramp=0.5),
    DoubleGust(CosGust(2, 3, 8), CosGust(8, 4, 10)),
])
def test_gusts_end(gust):
    assert gust(gust.end_time + 0.01) == 0
    assert max(gust(t) for t in np.linspace(0, gust.end_time, 500)) > 0
