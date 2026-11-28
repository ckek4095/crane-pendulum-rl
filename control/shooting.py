from dataclasses import replace

import numpy as np
from scipy.optimize import root

from crane.integrators import rk4_step
from crane.model import dynamics


def terminal_state(initial, forces, duration, params, steps_per_segment=40):
    state = np.asarray(initial, dtype=float)
    h = duration / (len(forces) * steps_per_segment)
    for force in forces:
        def rhs(t, y):
            return dynamics(y, force, params)

        for i in range(steps_per_segment):
            state = rk4_step(rhs, i * h, state, h)
    return state


def shoot(initial, target, duration, params, *, tol=1e-7, max_iterations=20):
    if not np.isfinite(duration) or duration <= 0:
        raise ValueError('duration must be finite and positive')
    target = np.asarray(target, dtype=float)
    forces = np.zeros(4)
    residual = terminal_state(initial, forces, duration, params) - target
    for _ in range(max_iterations):
        if np.linalg.norm(residual, np.inf) <= tol:
            return forces
        jacobian = np.empty((4, 4))
        for j in range(4):
            delta = 1e-5 * max(1, abs(forces[j]))
            offset = np.zeros(4)
            offset[j] = delta
            plus = terminal_state(initial, forces + offset, duration, params)
            minus = terminal_state(initial, forces - offset, duration, params)
            jacobian[:, j] = (plus - minus) / (2 * delta)
        try:
            correction = np.linalg.solve(jacobian, -residual)
        except np.linalg.LinAlgError as exc:
            raise RuntimeError('Shooting Jacobian is singular') from exc
        for k in range(12):
            candidate = forces + correction / 2**k
            trial = terminal_state(initial, candidate, duration, params) - target
            if np.linalg.norm(trial) < np.linalg.norm(residual):
                forces, residual = candidate, trial
                break
        else:
            raise RuntimeError('Newton step did not reduce the terminal error')
    if np.linalg.norm(residual, np.inf) <= tol:
        return forces
    raise RuntimeError('Shooting did not converge')


def minimum_time(distance, max_speed, max_acceleration):
    if not np.isfinite([distance, max_speed, max_acceleration]).all() or min(max_speed, max_acceleration) <= 0:
        raise ValueError('Expected finite distance and positive finite limits')
    distance = abs(distance)
    if distance <= max_speed**2 / max_acceleration:
        return 2 * np.sqrt(distance / max_acceleration)
    return distance / max_speed + max_speed / max_acceleration


def hoist_profile(t, duration, start, end):
    s = np.clip(t / duration, 0, 1)
    change = end - start
    return (start + change * s**3 * (10 - 15 * s + 6 * s**2),
            change * 30 * s**2 * (1 - s)**2 / duration,
            change * 60 * s * (1 - s) * (1 - 2 * s) / duration**2)


def shoot_switch_times(target, duration, start_length, end_length, accelerations,
                       params, *, guess, steps_per_segment=80, tol=1e-7):
    levels = np.asarray(accelerations, dtype=float)
    if (levels.shape != (5,) or not np.isfinite(levels).all()
            or not np.isfinite([target, duration, start_length, end_length]).all()
            or min(duration, start_length, end_length) <= 0 or steps_per_segment < 1):
        raise ValueError('Expected five accelerations and positive duration, lengths and step count')
    a_max = max(abs(levels))
    if params.max_cart_acceleration is not None and a_max > params.max_cart_acceleration:
        raise ValueError('An acceleration level exceeds the cart limit')
    if a_max == 0 or duration < 2 * np.sqrt(abs(target) / a_max):
        raise ValueError('Duration is too short or there is no cart acceleration')
    if params.max_cart_speed is not None and duration < minimum_time(target, params.max_cart_speed, a_max):
        raise ValueError('Duration is below the cart speed/acceleration lower bound')
    for s in (0, (3 - np.sqrt(3)) / 6, 0.5, (3 + np.sqrt(3)) / 6, 1):
        length, speed, acceleration = hoist_profile(s * duration, duration, start_length, end_length)
        if ((params.min_length is not None and length < params.min_length)
                or (params.max_length is not None and length > params.max_length)
                or (params.max_hoist_speed is not None and abs(speed) > params.max_hoist_speed)
                or (params.max_hoist_acceleration is not None
                    and abs(acceleration) > params.max_hoist_acceleration)):
            raise ValueError('Quintic hoist profile exceeds its limits')

    guess = np.asarray(guess, dtype=float)
    if guess.shape != (4,) or not np.isfinite(guess).all():
        raise ValueError('Expected four finite initial switching times')
    widths = np.diff(np.r_[0, guess, duration])
    if np.any(widths <= 0):
        raise ValueError('Initial switches must be strictly ordered inside the maneuver')
    trial_params = replace(params, max_force=None, max_cart_speed=None)
    desired = np.array([target, 0, 0, 0])

    def switches(log_widths):
        weights = np.r_[log_widths, 0.0]
        widths = np.exp(weights - weights.max())
        return duration * np.cumsum(widths)[:-1] / widths.sum()

    def propagate(times, plant):
        state = np.zeros(4)
        for left, right, level in zip(np.r_[0, times], np.r_[times, duration], levels):
            def rhs(t, y):
                length, speed, acceleration = hoist_profile(t, duration, start_length, end_length)
                return dynamics(np.r_[y, length, speed], level, plant, mode='kinematic',
                                hoist_acceleration=acceleration)[:4]

            h = (right - left) / steps_per_segment
            for i in range(steps_per_segment):
                state = rk4_step(rhs, left + i * h, state, h)
            rhs(right, state)
        return state

    def residual(log_widths):
        return propagate(switches(log_widths), trial_params) - desired

    result = root(residual, np.log(widths[:-1] / widths[-1]))
    times = switches(result.x)
    if (not np.isfinite(times).all() or np.any(np.diff(np.r_[0, times, duration]) <= 0)
            or np.linalg.norm(residual(result.x), np.inf) > tol):
        raise RuntimeError(f'Switch-time shooting did not converge: {result.message}')
    propagate(times, params)
    return times
