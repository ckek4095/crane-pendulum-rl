import numpy as np
import pytest
from scipy.integrate import solve_ivp

from control.pd import pd_force, pd_gains
from control.shooting import hoist_profile, minimum_time, shoot, shoot_switch_times, terminal_state
from control.zv import crane_frequency, shape_command, zv_shaper
from crane.integrators import adaptive_step, euler_step, integrate_fixed, rk4_step
from crane.model import InadmissibleMotion, drive_force_and_tension, dynamics, energy
from crane.params import CraneParams


@pytest.fixture
def free_crane():
    params = CraneParams()
    initial = np.array([0.0, 0.0, 0.3, 0.0])

    def rhs(t, state):
        return dynamics(state, 0.0, params)

    return rhs, initial, params


def test_variable_length_equations():
    params = CraneParams(cart_mass=5000, load_mass=8000, cart_drag=150)
    state = [0, 0.6, 0.2, -0.1, 12, 0.3]
    force, wind, hoist = 4000, 700, -0.2
    result = dynamics(state, force, params, wind_force=wind, hoist_acceleration=hoist)
    v, a, omega, alpha, ld, ldd = result
    theta, length = state[2], state[4]
    m = params.load_mass
    c, s = np.cos(theta), np.sin(theta)
    assert ldd == hoist and ld == state[5]
    assert ((params.cart_mass + m) * a + m * length * alpha * c + m * ldd * s
            + 2 * m * ld * omega * c - m * length * omega**2 * s
            == pytest.approx(force - params.cart_drag * v + wind))
    assert length * alpha + 2 * ld * omega + a * c + params.gravity * s == pytest.approx(wind / m * c)
    options = dict(wind_force=wind, hoist_acceleration=hoist, mode='kinematic')
    np.testing.assert_allclose(dynamics(state, a, params, **options), result)
    actual_force, tension = drive_force_and_tension(state, a, params, **options)
    assert actual_force == pytest.approx(force)
    assert tension == pytest.approx(m * (params.gravity * c + length * omega**2 - ldd - a * s) + wind * s)


def test_constraints_and_wind_equilibrium():
    params = CraneParams(max_force=2, min_length=0.5)
    state = [0, 0, 0, 0, 1, 0]
    with pytest.raises(InadmissibleMotion, match='Drive force'):
        dynamics(state, 1, params, mode='kinematic')
    with pytest.raises(InadmissibleMotion, match='Cable tension'):
        dynamics(state, 0, params, hoist_acceleration=params.gravity)
    wind = 1
    state[2] = np.arctan(wind / (params.load_mass * params.gravity))
    np.testing.assert_allclose(dynamics(state, -wind, params, wind_force=wind), 0, atol=1e-12)


def test_motion_profiles():
    assert minimum_time(30, 2.5, 0.5) == pytest.approx(17)
    assert hoist_profile(0, 20, 10, 15) == (10, 0, 0)
    assert hoist_profile(20, 20, 10, 15) == (15, 0, 0)


def test_switch_time_shooting():
    params = CraneParams(cart_mass=5000, load_mass=10000, length=10,
                         max_cart_speed=3, max_cart_acceleration=0.5,
                         min_length=5, max_length=25, max_hoist_speed=1,
                         max_hoist_acceleration=0.5, max_force=15000)
    levels = [0.5, 0.25, 0, -0.25, -0.5]
    times = shoot_switch_times(30, 22, 10, 12, levels, params,
                               guess=[3, 6, 15, 19])
    state = [0, 0, 0, 0, 10, 0]
    for start, end, level in zip(np.r_[0, times], np.r_[times, 22], levels):
        def rhs(t, y):
            _, _, hoist = hoist_profile(t, 22, 10, 12)
            return dynamics(y, level, params, mode='kinematic', hoist_acceleration=hoist)

        reference = solve_ivp(rhs, (start, end), state, atol=1e-11, rtol=1e-10)
        assert reference.success
        state = reference.y[:, -1]
    np.testing.assert_allclose(state, [30, 0, 0, 0, 12, 0], atol=1e-6, rtol=0)


def test_equilibrium():
    np.testing.assert_array_equal(dynamics(np.zeros(4), 0.0, CraneParams()), np.zeros(4))


@pytest.mark.parametrize('step,min_ratio', [(euler_step, 1.8), (rk4_step, 14)])
def test_convergence(step, min_ratio, free_crane):
    rhs, initial, _ = free_crane
    reference = solve_ivp(rhs, (0, 2), initial, rtol=1e-12, atol=1e-13, dense_output=True)
    assert reference.success
    errors = []
    for n in (40, 80):
        times = np.linspace(0, 2, n + 1)
        states = integrate_fixed(step, rhs, times, initial)
        errors.append(np.max(np.abs(states - reference.sol(times).T)))
    assert errors[0] > min_ratio * errors[1]


def test_adaptive_step(free_crane):
    rhs, initial, _ = free_crane
    state, used, suggested = adaptive_step(rhs, 0, initial, 1, atol=1e-9, rtol=0)
    assert 0 < used < 1 and suggested > 0
    reference = solve_ivp(rhs, (0, used), initial, rtol=1e-12, atol=1e-13)
    assert reference.success
    np.testing.assert_allclose(state, reference.y[:, -1], atol=2e-9, rtol=0)


def test_free_energy(free_crane):
    rhs, initial, params = free_crane
    states = integrate_fixed(rk4_step, rhs, np.linspace(0, 5, 501), initial)
    np.testing.assert_allclose([energy(y, params) for y in states], energy(initial, params),
                               atol=1e-7, rtol=0)


def test_zv_cancels_nominal_mode():
    omega = crane_frequency(CraneParams())
    delays, weights = zv_shaper(omega)
    assert sum(weights) == pytest.approx(1)
    assert abs(weights @ np.exp(1j * omega * delays)) < 1e-12
    command = shape_command(lambda t: 2.0, omega)
    assert command(-1) == 0 and command(0) == 1 and command(delays[1]) == 2


def test_pd():
    assert pd_force([0.1, 0.2, 0.3, 0.4], 0.5, 10, 5, 2, 3) == pytest.approx(1.2)


def test_pd_pole_placement():
    params = CraneParams()
    poles = [-1, -2, -3, -4]
    gains = pd_gains(params, poles)

    def closed_loop(state):
        return dynamics(state, pd_force(state, 0, *gains), params)

    offsets = 1e-6 * np.eye(4)
    jacobian = np.column_stack([(closed_loop(d) - closed_loop(-d)) / 2e-6 for d in offsets])
    np.testing.assert_allclose(np.sort(np.linalg.eigvals(jacobian)), sorted(poles), atol=1e-8)


def test_shooting():
    params = CraneParams()
    initial = np.zeros(4)
    target = np.array([0.5, 0.0, 0.0, 0.0])
    forces = shoot(initial, target, 4, params)
    np.testing.assert_allclose(terminal_state(initial, forces, 4, params, 160), target,
                               atol=1e-6, rtol=0)
