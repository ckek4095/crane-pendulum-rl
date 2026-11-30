from dataclasses import replace

import numpy as np
import pytest
from scipy.integrate import solve_ivp
from scipy.optimize import root
from scipy.special import ellipk

from control.shooting import shoot_switch_times
from crane.model import InadmissibleMotion
from crane.params import CraneParams


LEVELS = (0.5, 0.25, 0, -0.25, -0.5)
GUESS = (3, 6, 15, 19)


@pytest.fixture
def maneuver_params():
    return CraneParams(cart_mass=5000, load_mass=10000, length=10,
                       max_cart_speed=3, max_cart_acceleration=0.5,
                       min_length=5, max_length=25, max_hoist_speed=1,
                       max_hoist_acceleration=0.5, max_force=15000)


def reference_terminal(times, duration, start_length, end_length, levels, gravity):
    state = np.array([0, 0, 0, 0, start_length, 0])
    edges = np.r_[0, times, duration]
    for left, right, level in zip(edges[:-1], edges[1:], levels):
        def rhs(t, y):
            _, velocity, angle, omega, length, rate = y
            s = t / duration
            hoist = (end_length - start_length) * (60 * s - 180 * s**2 + 120 * s**3) / duration**2
            swing = -(2 * rate * omega + gravity * np.sin(angle) + level * np.cos(angle)) / length
            return [velocity, level, omega, swing, rate, hoist]

        result = solve_ivp(rhs, (left, right), state, method='DOP853', rtol=1e-11, atol=1e-12)
        assert result.success
        state = result.y[:, -1]
    return state


def test_switch_times_match_independent_root(maneuver_params):
    desired = np.array([30, 0, 0, 0, 12, 0])

    def terminal(times):
        return reference_terminal(times, 22, 10, 12, LEVELS, maneuver_params.gravity)

    reference = root(lambda times: terminal(times)[:4] - desired[:4], GUESS, tol=1e-10)
    assert reference.success, reference.message
    times = shoot_switch_times(30, 22, 10, 12, LEVELS, maneuver_params, guess=GUESS)
    assert np.all(np.diff(np.r_[0, times, 22]) > 0)
    np.testing.assert_allclose(times, reference.x, atol=2e-5, rtol=0)
    np.testing.assert_allclose(terminal(times), desired, atol=5e-7, rtol=0)


def test_switch_times_with_extra_level(maneuver_params):
    levels = (0.5, 0.25, 0.025, -0.025, -0.25, -0.5)
    times = shoot_switch_times(30, 22, 10, 12, levels, maneuver_params, guess=(3, 6, 10.5, 15, 19))
    assert times.shape == (5,)
    assert np.all(np.diff(np.r_[0, times, 22]) > 0)
    state = reference_terminal(times, 22, 10, 12, levels, maneuver_params.gravity)
    np.testing.assert_allclose(state, [30, 0, 0, 0, 12, 0], atol=5e-7, rtol=0)


def test_one_switch_can_close_all_terminal_residuals():
    params = CraneParams()
    level = 0.2
    angle = np.arctan(level / params.gravity)
    effective_gravity = np.hypot(params.gravity, level)
    period = 4 * np.sqrt(params.length / effective_gravity) * ellipk(np.sin(angle / 2)**2)
    target, duration = level * period**2, 2 * period
    levels = (level, -level)
    times = shoot_switch_times(target, duration, 1, 1, levels, params, guess=(0.9 * period,),
                               steps_per_segment=160, tol=1e-8)
    np.testing.assert_allclose(times, [period], atol=1e-8, rtol=0)
    state = reference_terminal(times, duration, 1, 1, levels, params.gravity)
    np.testing.assert_allclose(state, [target, 0, 0, 0, 1, 0], atol=1e-8, rtol=0)


def test_one_switch_fails_when_only_cart_reaches_target():
    params = CraneParams()
    levels = (0.5, -0.5)
    state = reference_terminal((3,), 6, 1, 1, levels, params.gravity)
    np.testing.assert_allclose(state[:2], [4.5, 0], atol=1e-10, rtol=0)
    assert np.linalg.norm(state[2:4], np.inf) > 0.01
    with pytest.raises(RuntimeError, match='did not converge'):
        shoot_switch_times(4.5, 6, 1, 1, levels, params, guess=(3,),
                           steps_per_segment=20, max_iterations=8)


@pytest.mark.parametrize(('duration', 'force', 'reason'), [
    (15.8, 15000, 'cart speed/acceleration lower bound'),
    (22, 3000, 'drive force lower bound'),
])
def test_switch_times_reject_impossible_duration(maneuver_params, duration, force, reason):
    params = replace(maneuver_params, max_force=force)
    with pytest.raises(ValueError, match=reason):
        shoot_switch_times(30, duration, 10, 12, LEVELS, params, guess=GUESS)


def test_force_limit_is_checked_after_shooting(maneuver_params):
    params = replace(maneuver_params, max_force=4000)
    with pytest.raises(InadmissibleMotion, match='Drive force'):
        shoot_switch_times(30, 22, 10, 12, LEVELS, params, guess=GUESS, steps_per_segment=20)


@pytest.mark.parametrize(('guess', 'reason'), [
    ((3, 6, 6, 19), 'strictly ordered'),
    ((3, 6, np.nextafter(6., 7.), 19), 'strictly ordered|too short to integrate'),
    ((3, 6, np.nan, 19), 'finite initial switch'),
    ((3, 6, 19), 'finite initial switch'),
])
def test_switch_times_reject_invalid_guess(maneuver_params, guess, reason):
    with pytest.raises(ValueError, match=reason):
        shoot_switch_times(30, 22, 10, 12, LEVELS, maneuver_params, guess=guess)


def test_switch_times_honor_iteration_budget(maneuver_params):
    with pytest.raises(RuntimeError, match='terminal error .* exceeds'):
        shoot_switch_times(30, 22, 10, 12, LEVELS, maneuver_params, guess=GUESS,
                           steps_per_segment=20, max_iterations=0)
