import numpy as np

from .params import CraneParams


class InadmissibleMotion(ValueError):
    pass


def _evaluate(state, command, params, hoist_acceleration, wind_force, mode):
    if len(state) == 4:
        if hoist_acceleration != 0:
            raise ValueError('Hoist motion requires length and length rate in the state')
        state = (*state, params.length, 0.0)
    _, velocity, angle, omega, length, length_rate = state
    if not np.isfinite([*state, command, hoist_acceleration, wind_force]).all():
        raise ValueError('State and inputs must be finite')
    if length <= 0:
        raise InadmissibleMotion('Cable length must be positive')

    m, g = params.load_mass, params.gravity
    total_mass = params.cart_mass + m
    sin_angle, cos_angle = np.sin(angle), np.cos(angle)
    coupling = m * length * cos_angle
    horizontal = (wind_force - params.cart_drag * velocity
                  - m * hoist_acceleration * sin_angle
                  - 2 * m * length_rate * omega * cos_angle
                  + m * length * omega**2 * sin_angle)
    angular = wind_force / m * cos_angle - 2 * length_rate * omega - g * sin_angle
    if mode == 'force':
        force = command
        matrix = np.array([[total_mass, coupling], [cos_angle, length]])
        acceleration, angular_acceleration = np.linalg.solve(matrix, [force + horizontal, angular])
    elif mode == 'kinematic':
        acceleration = command
        angular_acceleration = (angular - acceleration * cos_angle) / length
        force = total_mass * acceleration + coupling * angular_acceleration - horizontal
    else:
        raise ValueError("mode must be 'force' or 'kinematic'")

    tension = (m * (g * cos_angle + length * omega**2 - hoist_acceleration
                    - acceleration * sin_angle) + wind_force * sin_angle)
    if not np.isfinite([force, tension, acceleration, angular_acceleration]).all():
        raise InadmissibleMotion('Non-finite dynamics')
    if tension <= 0:
        raise InadmissibleMotion('Cable tension must be positive')
    for name, value, limit in (
        ('Drive force', force, params.max_force),
        ('Cart speed', velocity, params.max_cart_speed),
        ('Cart acceleration', acceleration, params.max_cart_acceleration),
        ('Hoist speed', length_rate, params.max_hoist_speed),
        ('Hoist acceleration', hoist_acceleration, params.max_hoist_acceleration),
    ):
        if limit is not None and abs(value) > limit:
            raise InadmissibleMotion(f'{name} exceeds its limit')
    if ((params.min_length is not None and length < params.min_length)
            or (params.max_length is not None and length > params.max_length)):
        raise InadmissibleMotion('Cable length is outside its limits')

    derivative = np.array([velocity, acceleration, omega, angular_acceleration,
                           length_rate, hoist_acceleration])
    return derivative, force, tension


def dynamics(state: np.ndarray, force: float, params: CraneParams, *,
             hoist_acceleration=0.0, wind_force=0.0, mode='force') -> np.ndarray:
    derivative, _, _ = _evaluate(state, force, params, hoist_acceleration, wind_force, mode)
    return derivative[:len(state)]


def drive_force_and_tension(state, command, params, *, hoist_acceleration=0.0,
                            wind_force=0.0, mode='force'):
    _, force, tension = _evaluate(state, command, params, hoist_acceleration, wind_force, mode)
    return force, tension


def energy(state: np.ndarray, params: CraneParams) -> float:
    _, velocity, angle, angular_velocity = state[:4]
    length, length_rate = state[4:] if len(state) == 6 else (params.length, 0.0)
    m = params.load_mass
    return float(
        0.5 * (params.cart_mass + m) * velocity**2
        + m * length * np.cos(angle) * velocity * angular_velocity
        + 0.5 * m * length**2 * angular_velocity**2
        + 0.5 * m * length_rate**2
        + m * velocity * length_rate * np.sin(angle)
        + m * params.gravity * (params.length - length * np.cos(angle))
    )
