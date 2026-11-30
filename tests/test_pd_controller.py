from dataclasses import replace

import numpy as np
import pytest

from control.pd import PDController, pd_force, pd_gains
from crane.integrators import rk4_step
from crane.model import dynamics
from crane.params import CraneParams


POLES = (-0.4, -0.6, -0.5 + 1j, -0.5 - 1j)


@pytest.fixture
def crane_params():
    return CraneParams(cart_mass=5000, load_mass=10000, length=10, cart_drag=200,
                       max_force=15000, max_cart_speed=3, max_cart_acceleration=0.8,
                       max_hoist_speed=1, max_hoist_acceleration=0.5,
                       min_length=5, max_length=25)


def test_observation_order_and_action_shape():
    params = CraneParams(cart_mass=5000, load_mass=10000, length=10, cart_drag=200)
    controller = PDController(params, 30, 12, poles=POLES, kp_l=0.3, kd_l=0.9)
    x_error, velocity, l_error, length_rate, angle, omega = obs = [-1.25, 0.6, 2, -0.15, 0.05, -0.1]
    gains = pd_gains(params, POLES, length=12 + l_error)
    expected_force = pd_force([30 + x_error, velocity, angle, omega], 30, *gains)
    action = controller.act(obs)
    assert isinstance(action, np.ndarray)
    assert action.shape == (2,)
    np.testing.assert_allclose(action, [expected_force, -0.3 * l_error - 0.9 * length_rate])


def test_equilibrium_after_reset(crane_params):
    controller = PDController(crane_params, 30, 12)
    obs = [-30, 0, -2, 0, 0, 0]
    initial_action = controller.act(obs)
    assert controller.reset() is None
    np.testing.assert_array_equal(controller.act(np.zeros(6)), np.zeros(2))
    np.testing.assert_array_equal(controller.act(obs), initial_action)


@pytest.mark.parametrize('direction', [-1, 1])
def test_actuator_saturation_and_hoist_speed_guard(direction):
    params = CraneParams(length=10, max_force=2, max_hoist_speed=1, max_hoist_acceleration=0.5,
                         min_length=5, max_length=25)
    controller = PDController(params, 30, 15)
    obs = [-direction * 100, 0, -direction * 8, 0, 0, 0]
    np.testing.assert_array_equal(controller.act(obs), [direction * 2, direction * 0.5])
    obs[3] = direction * 0.95
    assert 0 < direction * controller.act(obs)[1] < params.max_hoist_acceleration
    obs[3] = direction * params.max_hoist_speed
    assert direction * controller.act(obs)[1] <= 0
    obs[3] = direction * 1.05
    assert direction * controller.act(obs)[1] < 0


@pytest.mark.parametrize(('target', 'direction'), [(5, -1), (25, 1)])
def test_hoist_brakes_near_length_limits(crane_params, target, direction):
    controller = PDController(crane_params, 30, target, kp_l=4)
    assert direction * controller.act([0, 0, -direction * 0.4, direction * 0.3, 0, 0])[1] < 0


def test_nominal_cart_acceleration_and_speed_guards(crane_params):
    controller = PDController(crane_params, 30, 12)

    def acceleration(velocity):
        state = [0, velocity, 0, -0.1, 10, 0.2]
        force, hoist = controller.act([-30, velocity, -2, 0.2, 0, -0.1])
        return dynamics(state, force, crane_params, hoist_acceleration=hoist)[1]

    assert 0 < acceleration(2.6) < acceleration(0) <= crane_params.max_cart_acceleration
    assert acceleration(crane_params.max_cart_speed) <= 0


def test_cart_guard_uses_the_same_action_across_mass_interval(crane_params):
    controller = PDController(crane_params, 30, 12)
    state = [0, 1.5, -0.07, -0.1, 10, 0.2]
    force, hoist = controller.act([-30, 1.5, -2, 0.2, -0.07, -0.1])
    predicted_limit = controller.cart_acceleration_fraction * crane_params.max_cart_acceleration
    for fraction in (0.7, 1, 1.3):
        plant = replace(crane_params, load_mass=fraction * crane_params.load_mass)
        acceleration = dynamics(state, force, plant, hoist_acceleration=hoist)[1]
        assert abs(acceleration) <= predicted_limit + 1e-12


@pytest.mark.parametrize('length', [5, 25])
def test_scheduled_poles_at_fixed_length(length):
    params = CraneParams(cart_mass=5000, load_mass=10000, length=10, cart_drag=200)
    controller = PDController(params, 0, length, poles=POLES)

    def rhs(state):
        x, velocity, angle, omega = state
        force, hoist = controller.act([x, velocity, 0, 0, angle, omega])
        return dynamics([x, velocity, angle, omega, length, 0], force, params,
                        hoist_acceleration=hoist)[:4]

    offsets = 1e-6 * np.eye(4)
    jacobian = np.column_stack([(rhs(d) - rhs(-d)) / 2e-6 for d in offsets])
    np.testing.assert_allclose(np.sort_complex(np.linalg.eigvals(jacobian)),
                               np.sort_complex(POLES), atol=1e-8, rtol=0)


def test_nominal_closed_loop_move_and_hoist(crane_params):
    x_target, l_target = 30, 12
    controller = PDController(crane_params, x_target, l_target)
    state = np.array([0, 0, 0, 0, crane_params.length, 0])
    dt = 0.05
    for t in np.arange(0, 36, dt):
        x, velocity, angle, omega, length, length_rate = state
        force, hoist = controller.act([x - x_target, velocity, length - l_target,
                                       length_rate, angle, omega])

        def rhs(t, y):
            return dynamics(y, force, crane_params, hoist_acceleration=hoist)

        state = rk4_step(rhs, t, state, dt)
        rhs(t + dt, state)

    np.testing.assert_allclose(state, [x_target, 0, 0, 0, l_target, 0], atol=0.01, rtol=0)
