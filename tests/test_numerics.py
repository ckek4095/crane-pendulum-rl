import numpy as np
import pytest
from scipy.integrate import solve_ivp

from control.zv import shape_command
from crane.integrators import integrate_adaptive, integrate_fixed, rk4_step
from crane.model import drive_force_and_tension, dynamics, energy
from crane.params import CraneParams
from crane.scaling import CraneScaling
from experiments.adiabatic import adiabatic_trajectory, swing_action
from experiments.common import report_params


def test_crane_scales_and_limits():
    params = report_params()
    scaling = CraneScaling(params)
    length, gravity = params.length, params.gravity
    mass = params.cart_mass + params.load_mass
    time = np.sqrt(length / gravity)
    velocity, force = length / time, mass * gravity
    scaled = scaling.to_dimensionless_params()
    assert scaled.length == scaled.gravity == 1.0
    assert scaled.cart_mass == pytest.approx(params.cart_mass / mass)
    assert scaled.load_mass == pytest.approx(params.load_mass / mass)
    assert scaled.cart_drag == pytest.approx(params.cart_drag * time / mass)
    assert scaled.max_force == pytest.approx(params.max_force / force)
    assert scaled.max_cart_speed == pytest.approx(params.max_cart_speed / velocity)
    assert scaled.max_hoist_speed == pytest.approx(params.max_hoist_speed / velocity)
    assert scaled.max_cart_acceleration == pytest.approx(params.max_cart_acceleration / gravity)
    assert scaled.max_hoist_acceleration == pytest.approx(params.max_hoist_acceleration / gravity)
    assert scaled.min_length == pytest.approx(params.min_length / length)
    assert scaled.max_length == pytest.approx(params.max_length / length)
    assert CraneScaling(CraneParams()).to_dimensionless_params().max_force is None

    state = np.array([2 * length, -2 * velocity, 0.3, 3 / time])
    np.testing.assert_allclose(scaling.to_dimensionless_state(state), [2, -2, 0.3, 3])
    np.testing.assert_allclose(scaling.to_physical_state([2, -2, 0.3, 3]), state)
    np.testing.assert_allclose(scaling.to_dimensionless_time([0, time]), [0, 1])
    np.testing.assert_allclose(scaling.to_physical_time([0, 1]), [0, time])


@pytest.mark.parametrize('mode,amplitude', [('force', 450), ('kinematic', 0.16)])
def test_dimensionless_trajectory_with_wind_and_hoist(mode, amplitude):
    params = report_params()
    scaling = CraneScaling(params)
    scaled_params = scaling.to_dimensionless_params()
    initial = np.array([1.3, 0.12, 0.024, -0.008, 11.0, 0.15])
    times = np.linspace(0.25, 4.75, 181)

    def inputs(t):
        return amplitude * np.cos(0.7 * t), 0.19 * np.sin(0.6 * t + 0.4), 500 + 400 * np.sin(1.25 * t)

    def physical_rhs(t, state):
        command, hoist, wind = inputs(t)
        return dynamics(state, command, params, hoist_acceleration=hoist, wind_force=wind, mode=mode)

    def scaled_inputs(t):
        command, hoist, wind = inputs(scaling.to_physical_time(t))
        return scaling.to_dimensionless_inputs(command, hoist_acceleration=hoist, wind_force=wind, mode=mode)

    def scaled_rhs(t, state):
        command, hoist, wind = scaled_inputs(t)
        return dynamics(state, command, scaled_params, hoist_acceleration=hoist, wind_force=wind, mode=mode)

    physical = integrate_fixed(rk4_step, physical_rhs, times, initial)
    scaled_times = scaling.to_dimensionless_time(times)
    scaled_initial = scaling.to_dimensionless_state(initial)
    scaled = integrate_fixed(rk4_step, scaled_rhs, scaled_times, scaled_initial)
    np.testing.assert_allclose(scaling.to_physical_state(scaled), physical, atol=2e-12, rtol=2e-12)

    command, hoist, wind = inputs(times[0])
    scaled_command, scaled_hoist, scaled_wind = scaled_inputs(scaled_times[0])
    np.testing.assert_allclose(scaling.to_physical_inputs(
        scaled_command, hoist_acceleration=scaled_hoist, wind_force=scaled_wind, mode=mode),
        (command, hoist, wind))
    physical_loads = drive_force_and_tension(initial, command, params, hoist_acceleration=hoist,
                                             wind_force=wind, mode=mode)
    scaled_loads = drive_force_and_tension(scaled_initial, scaled_command, scaled_params,
                                           hoist_acceleration=scaled_hoist, wind_force=scaled_wind, mode=mode)
    np.testing.assert_allclose(np.array(scaled_loads) * scaling.force, physical_loads, rtol=1e-12)


def test_adaptive_matches_reference_with_wind_and_hoist():
    params = report_params()
    t_span = (0.25, 12.1)
    initial = [0.0, 0.05, 0.04, -0.01, params.length, 0.1]
    max_step = 0.4

    def rhs(t, state):
        assert t_span[0] <= t <= t_span[1]
        return dynamics(state, 0.15 * np.sin(0.8 * t), params, mode='kinematic',
                        hoist_acceleration=0.2 * np.cos(0.6 * t), wind_force=900 * np.sin(1.2 * t))

    times, states = integrate_adaptive(rhs, t_span, initial, 8.0, max_step=max_step,
                                       atol=1e-10, rtol=1e-9)
    assert times[0] == t_span[0] and times[-1] == t_span[1]
    steps = np.diff(times)
    assert np.all((steps > 0) & (steps <= max_step + 1e-14))
    assert steps[0] < max_step
    assert states.shape == (times.size, len(initial))
    reference = solve_ivp(rhs, t_span, initial, method='DOP853', atol=1e-13, rtol=1e-13, dense_output=True)
    assert reference.success
    np.testing.assert_allclose(states, reference.sol(times).T, atol=1e-7, rtol=0)


def test_adaptive_clips_to_adjacent_float_endpoint():
    start = 1.0
    end = np.nextafter(start, np.inf)

    def rhs(t, state):
        assert start <= t <= end
        return np.ones_like(state)

    times, states = integrate_adaptive(rhs, (start, end), [0.0], 1.0)
    np.testing.assert_array_equal(times, [start, end])
    np.testing.assert_array_equal(states[:, 0], [0.0, end - start])


def test_adaptive_zero_duration_and_step_budget():
    times, states = integrate_adaptive(lambda t, y: pytest.fail('RHS evaluated'), (2, 2), [3], 1)
    np.testing.assert_array_equal(times, [2])
    np.testing.assert_array_equal(states, [[3]])
    with pytest.raises(RuntimeError, match='max_steps'):
        integrate_adaptive(lambda t, y: np.zeros_like(y), (0, 1), [0], 0.2,
                           max_step=0.2, max_steps=2)


def test_fixed_cart_energy_is_conserved():
    params = report_params()
    initial = [0.0, 0.0, 0.1, 0.0]

    def rhs(t, state):
        return dynamics(state, 0.0, params, mode='kinematic')

    states = integrate_fixed(rk4_step, rhs, np.linspace(0, 30, 1501), initial)
    values = np.array([energy(state, params) for state in states])
    np.testing.assert_array_equal(states[:, :2], np.zeros_like(states[:, :2]))
    assert np.max(np.abs(values / values[0] - 1)) < 1e-8


def test_adiabatic_action_is_nearly_invariant():
    params = report_params()
    _, states = adiabatic_trajectory(params)
    length, length_rate = states[:, 4], states[:, 5]
    assert length[-1] == pytest.approx(6.0, abs=1e-10)
    assert length_rate[-1] == pytest.approx(0.0, abs=1e-10)
    action = swing_action(states, params)
    deviation = action / action[0] - 1
    assert np.max(np.abs(deviation)) < 0.012
    assert abs(deviation[-1]) < 5e-4


def test_swing_action_excludes_hoisting_energy():
    params = report_params()
    angle, angular_rate, length = 0.07, -0.02, 12.0
    states = [[0, 0, angle, angular_rate, length, rate] for rate in (0.0, 0.5)]
    swing_energy = params.load_mass * (0.5 * (length * angular_rate)**2
                                       + params.gravity * length * (1 - np.cos(angle)))
    expected = swing_energy / np.sqrt(params.gravity / length)
    np.testing.assert_allclose(swing_action(states, params), expected, rtol=1e-12)


def test_linear_kinematic_zv_cancels_rest_to_rest_move():
    params = report_params()
    length = params.length
    frequency = np.sqrt(params.gravity / length)
    amplitude, duration = 0.5, 5.0

    def acceleration(t):
        u = t / duration
        return amplitude * np.sin(2 * np.pi * u) * np.sin(np.pi * u)**2 if 0 < u < 1 else 0.0

    stop = duration + np.pi / frequency
    after_stop = stop + np.linspace(0, 2 * np.pi / frequency, 701)
    times = np.r_[np.linspace(0, stop, 901)[:-1], after_stop]
    post_stop = times >= stop

    def trajectory(command):
        def rhs(t, state):
            _, speed, angle, rate = state
            a = command(t)
            return np.array([speed, a, rate, -frequency**2 * angle - a / length])

        return integrate_fixed(rk4_step, rhs, times, np.zeros(4))

    unshaped = trajectory(acceleration)
    shaped = trajectory(shape_command(acceleration, frequency))
    displacement = 3 * amplitude * duration**2 / (16 * np.pi)
    np.testing.assert_allclose(shaped[post_stop, 0], displacement, atol=1e-8, rtol=0)
    assert np.max(np.abs(shaped[post_stop, 1])) < 1e-8
    unshaped_residual = np.max(np.abs(unshaped[post_stop, 2]))
    shaped_residual = np.max(np.abs(shaped[post_stop, 2]))
    assert unshaped_residual > 1e-3
    assert shaped_residual < 1e-6
