from dataclasses import replace

import numpy as np

from crane.integrators import rk4_step
from crane.model import InadmissibleMotion, dynamics


def terminal_state(initial, forces, duration, params, steps_per_segment=40):
    state = np.asarray(initial, dtype=float)
    h = duration / (len(forces) * steps_per_segment)
    for force in forces:
        def rhs(t, y):
            return dynamics(y, force, params)

        for i in range(steps_per_segment):
            state = rk4_step(rhs, i * h, state, h)
    return state


def _newton(residual_at, values, tol, max_iterations):
    if not np.isfinite(tol) or tol <= 0:
        raise ValueError('tol must be finite and positive')
    if not isinstance(max_iterations, (int, np.integer)) or max_iterations < 0:
        raise ValueError('max_iterations must be a nonnegative integer')

    def evaluate(point):
        with np.errstate(over='raise', invalid='raise', divide='raise', under='ignore'):
            residual = residual_at(point)
        if not np.isfinite(residual).all():
            raise FloatingPointError('Non-finite terminal residual')
        return residual

    def trial(point):
        if not np.isfinite(point).all():
            return None
        try:
            return evaluate(point)
        except (ValueError, FloatingPointError, np.linalg.LinAlgError):
            return None

    try:
        residual = evaluate(values)
    except (FloatingPointError, np.linalg.LinAlgError) as exc:
        raise RuntimeError('Shooting did not converge: invalid initial trajectory') from exc
    if residual.ndim != 1:
        raise ValueError('Expected a vector of terminal residuals')
    for _ in range(max_iterations):
        error = np.linalg.norm(residual, np.inf)
        if error <= tol:
            return values
        jacobian = np.empty((residual.size, values.size))
        for j in range(values.size):
            delta = 1e-5 * max(1, abs(values[j]))
            offset = np.zeros_like(values)
            for k in range(12):
                offset[j] = delta / 2**k
                with np.errstate(over='ignore'):
                    plus = trial(values + offset)
                    minus = trial(values - offset)
                    if plus is not None and minus is not None:
                        column = (plus - minus) / (2 * offset[j])
                        if np.isfinite(column).all():
                            jacobian[:, j] = column
                            break
            else:
                raise RuntimeError('Shooting did not converge: invalid central difference')
        try:
            if jacobian.shape[0] == jacobian.shape[1]:
                correction = np.linalg.solve(jacobian, -residual)
            else:
                correction = np.linalg.lstsq(jacobian, -residual, rcond=None)[0]
        except np.linalg.LinAlgError as exc:
            raise RuntimeError('Shooting did not converge: could not solve the Jacobian system') from exc
        if not np.isfinite(correction).all():
            raise RuntimeError('Shooting did not converge: non-finite Newton step')
        norm = np.linalg.norm(residual / error)
        for k in range(12):
            with np.errstate(over='ignore'):
                candidate = values + correction / 2**k
                candidate_residual = trial(candidate)
                improved = (candidate_residual is not None
                            and (np.linalg.norm(candidate_residual, np.inf) <= tol
                                 or np.linalg.norm(candidate_residual / error) < norm))
            if improved:
                values, residual = candidate, candidate_residual
                break
        else:
            raise RuntimeError(f'Shooting did not converge: no step reduced the terminal error ({error:.3g})')
    error = np.linalg.norm(residual, np.inf)
    if error <= tol:
        return values
    raise RuntimeError(f'Shooting did not converge: terminal error {error:.3g} exceeds {tol:g}')


def shoot(initial, target, duration, params, *, tol=1e-7, max_iterations=20):
    if not np.isfinite(duration) or duration <= 0:
        raise ValueError('duration must be finite and positive')
    target = np.asarray(target, dtype=float)

    def residual(forces):
        return terminal_state(initial, forces, duration, params) - target

    return _newton(residual, np.zeros(4), tol, max_iterations)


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
            change * 60 * s * (1 - s) * (1 - 2 * s) / duration / duration)


def shoot_switch_times(target, duration, start_length, end_length, accelerations,
                       params, *, guess, steps_per_segment=80, tol=1e-7, max_iterations=20):
    levels = np.asarray(accelerations, dtype=float)
    if levels.ndim != 1 or levels.size < 2 or not np.isfinite(levels).all():
        raise ValueError('Expected at least two finite acceleration levels')
    if (not np.isfinite([target, duration, start_length, end_length]).all()
            or min(duration, start_length, end_length) <= 0):
        raise ValueError('Expected a finite target and positive finite duration and lengths')
    if not isinstance(steps_per_segment, (int, np.integer)) or steps_per_segment < 1:
        raise ValueError('steps_per_segment must be a positive integer')
    a_max = max(abs(levels))
    if params.max_cart_acceleration is not None and a_max > params.max_cart_acceleration:
        raise ValueError('An acceleration level exceeds the cart limit')
    if a_max == 0:
        raise ValueError('At least one cart acceleration level must be nonzero')
    if duration < 2 * np.sqrt(abs(target) / a_max):
        raise ValueError('Duration is below the cart acceleration lower bound')
    if params.max_cart_speed is not None and duration < minimum_time(target, params.max_cart_speed, a_max):
        raise ValueError('Duration is below the cart speed/acceleration lower bound')
    if params.max_force is not None:
        drag_force_bound = 0.0
        if params.cart_drag:
            speed_bound = a_max * (duration / 2)
            if params.max_cart_speed is not None:
                speed_bound = min(speed_bound, params.max_cart_speed)
            drag_force_bound = params.cart_drag * speed_bound
        com_acceleration_bound = ((params.max_force + drag_force_bound)
                                  / (params.cart_mass + params.load_mass))
        if duration < 2 * np.sqrt(abs(target) / com_acceleration_bound):
            raise ValueError('Duration is below the drive force lower bound')
    for s in (0, (3 - np.sqrt(3)) / 6, 0.5, (3 + np.sqrt(3)) / 6, 1):
        with np.errstate(over='ignore', divide='ignore', invalid='ignore'):
            length, speed, acceleration = hoist_profile(s * duration, duration, start_length, end_length)
        if (not np.isfinite([length, speed, acceleration]).all() or length <= 0
                or (params.min_length is not None and length < params.min_length)
                or (params.max_length is not None and length > params.max_length)
                or (params.max_hoist_speed is not None and abs(speed) > params.max_hoist_speed)
                or (params.max_hoist_acceleration is not None
                    and abs(acceleration) > params.max_hoist_acceleration)):
            raise ValueError('Quintic hoist profile exceeds its limits')

    guess = np.asarray(guess, dtype=float)
    if guess.shape != (levels.size - 1,) or not np.isfinite(guess).all():
        raise ValueError('Expected one finite initial switch between adjacent acceleration levels')
    edges = np.r_[0, guess, duration]
    if not np.all(edges[1:] > edges[:-1]):
        raise ValueError('Initial switches must be strictly ordered inside the maneuver')
    widths = np.diff(edges)
    trial_params = replace(params, max_force=None, max_cart_speed=None)
    desired = np.array([target, 0, 0, 0])

    def switches(log_widths):
        weights = np.r_[log_widths, 0.0]
        widths = np.exp(weights - weights.max())
        times = (np.cumsum(widths)[:-1] / widths.sum()) * duration
        edges = np.r_[0, times, duration]
        if not np.all(edges[1:] > edges[:-1]):
            raise InadmissibleMotion('Switches must be strictly ordered inside the maneuver')
        return times

    def propagate(times, plant):
        state = np.zeros(4)
        edges = np.r_[0, times, duration]
        for left, right, level in zip(edges[:-1], edges[1:], levels):
            def rhs(t, y):
                length, speed, acceleration = hoist_profile(t, duration, start_length, end_length)
                return dynamics(np.r_[y, length, speed], level, plant, mode='kinematic',
                                hoist_acceleration=acceleration)[:4]

            h = (right - left) / steps_per_segment
            if left + h <= left or right - h >= right:
                raise InadmissibleMotion('A switching segment is too short to integrate')
            for i in range(steps_per_segment):
                state = rk4_step(rhs, left + i * h, state, h)
            rhs(right, state)
        return state

    def residual(log_widths):
        return propagate(switches(log_widths), trial_params) - desired

    log_widths = _newton(residual, np.log(widths[:-1]) - np.log(widths[-1]), tol, max_iterations)
    times = switches(log_widths)
    propagate(times, params)
    return times
