import numpy as np


def pd_force(state, target, kp_x, kd_x, kp_angle, kd_angle):
    position, velocity, angle, angular_velocity = state[:4]
    return (kp_x * (target - position) - kd_x * velocity
            - kp_angle * angle - kd_angle * angular_velocity)


def _pole_coefficients(poles):
    poles = np.asarray(poles, dtype=complex)
    if poles.shape != (4,) or not np.isfinite(poles).all() or np.any(poles.real >= 0):
        raise ValueError('Expected four finite poles with negative real parts')
    if not np.array_equal(np.sort_complex(poles), np.sort_complex(poles.conj())):
        raise ValueError('Complex poles must occur in conjugate pairs')
    return np.poly(poles).real[1:]


def _gains_at_length(params, coefficients, length):
    if not np.isfinite(length) or length <= 0:
        raise ValueError('Cable length must be finite and positive')
    a3, a2, a1, a0 = coefficients
    mass_length = params.cart_mass * length
    kp_x = mass_length * a0 / params.gravity
    damping = mass_length * a1 / params.gravity
    return np.array([
        kp_x,
        damping - params.cart_drag,
        (params.cart_mass + params.load_mass) * params.gravity + length * kp_x - mass_length * a2,
        length * damping - mass_length * a3,
    ])


def pd_gains(params, poles, *, length=None):
    return _gains_at_length(params, _pole_coefficients(poles),
                            params.length if length is None else length)


class PDController:
    def __init__(self, params, x_target, l_target, *,
                 poles=(-0.35, -0.5, -0.55 + 1j, -0.55 - 1j), kp_l=0.25, kd_l=1.0,
                 mass_uncertainty=0.3, cart_acceleration_fraction=0.56):
        if not np.isfinite([x_target, l_target]).all() or l_target <= 0:
            raise ValueError('Expected finite targets and a positive cable length')
        if ((params.min_length is not None and l_target < params.min_length)
                or (params.max_length is not None and l_target > params.max_length)):
            raise ValueError('Target cable length is outside its limits')
        if not np.isfinite([kp_l, kd_l]).all() or min(kp_l, kd_l) <= 0:
            raise ValueError('Hoist gains must be finite and positive')
        if not np.isfinite(mass_uncertainty) or not 0 <= mass_uncertainty < 1:
            raise ValueError('Mass uncertainty must be a fraction in [0, 1)')
        if not np.isfinite(cart_acceleration_fraction) or not 0 < cart_acceleration_fraction <= 1:
            raise ValueError('Cart acceleration fraction must be in (0, 1]')
        self.params = params
        self.cart_acceleration_fraction = cart_acceleration_fraction
        self._mass_bounds = params.load_mass * (1 + mass_uncertainty * np.array([-1, 1]))
        self.x_target = x_target
        self.l_target = l_target
        self.kp_l = kp_l
        self.kd_l = kd_l
        self._coefficients = _pole_coefficients(poles)

    def reset(self) -> None:
        pass

    def act(self, obs) -> np.ndarray:
        obs = np.asarray(obs, dtype=float)
        if obs.shape != (6,) or not np.isfinite(obs).all():
            raise ValueError('Expected six finite observations')
        x_error, velocity, l_error, length_rate, angle, angular_velocity = obs
        length = self.l_target + l_error
        gains = _gains_at_length(self.params, self._coefficients, length)
        force = pd_force((x_error, velocity, angle, angular_velocity), 0, *gains)
        hoist = self._hoist_acceleration(l_error, length, length_rate)
        force = self._limit_cart_force(force, velocity, length, angle, angular_velocity, hoist)
        return np.array([force, hoist])

    def _hoist_acceleration(self, l_error, length, length_rate):
        params = self.params
        desired_rate = -self.kp_l / self.kd_l * l_error
        boundary_gain = self.kd_l / 4
        if params.min_length is not None:
            desired_rate = max(desired_rate, boundary_gain * (params.min_length - length))
        if params.max_length is not None:
            desired_rate = min(desired_rate, boundary_gain * (params.max_length - length))
        if params.max_hoist_speed is not None:
            limit = params.max_hoist_speed
            desired_rate = np.clip(desired_rate, -limit, limit)
        acceleration = self.kd_l * (desired_rate - length_rate)
        if params.max_hoist_acceleration is not None:
            limit = params.max_hoist_acceleration
            acceleration = np.clip(acceleration, -limit, limit)
        return acceleration

    def _limit_cart_force(self, force, velocity, length, angle, angular_velocity, hoist):
        params = self.params
        if params.max_cart_speed is not None or params.max_cart_acceleration is not None:
            if params.max_cart_speed is None:
                lower, upper = -np.inf, np.inf
            else:
                limit = 0.9 * params.max_cart_speed
                speed_guard_time = 1.0
                lower = (-limit - velocity) / speed_guard_time
                upper = (limit - velocity) / speed_guard_time
            if params.max_cart_acceleration is not None:
                limit = self.cart_acceleration_fraction * params.max_cart_acceleration
                lower, upper = np.clip([lower, upper], -limit, limit)

            sine, cosine = np.sin(angle), np.cos(angle)
            mass = params.cart_mass + self._mass_bounds * sine**2
            bias = (self._mass_bounds * sine * (params.gravity * cosine + length * angular_velocity**2 - hoist)
                    - params.cart_drag * velocity)
            lower_force = np.max(mass * lower - bias)
            upper_force = np.min(mass * upper - bias)
            force = (np.clip(force, lower_force, upper_force) if lower_force <= upper_force
                     else (lower_force + upper_force) / 2)
        if params.max_force is not None:
            limit = params.max_force
            force = np.clip(force, -limit, limit)
        return force
