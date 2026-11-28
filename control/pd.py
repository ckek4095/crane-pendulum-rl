import numpy as np
from scipy.signal import place_poles


def pd_force(state, target, kp_x, kd_x, kp_angle, kd_angle):
    position, velocity, angle, angular_velocity = state[:4]
    return (kp_x * (target - position) - kd_x * velocity
            - kp_angle * angle - kd_angle * angular_velocity)


def pd_gains(params, poles):
    poles = np.asarray(poles)
    if poles.shape != (4,) or not np.isfinite(poles).all() or np.any(poles.real >= 0):
        raise ValueError('Expected four finite poles with negative real parts')

    M, m, length, g = params.cart_mass, params.load_mass, params.length, params.gravity
    A = np.array([
        [0, 1, 0, 0],
        [0, -params.cart_drag / M, m * g / M, 0],
        [0, 0, 0, 1],
        [0, params.cart_drag / (M * length), -(M + m) * g / (M * length), 0],
    ])
    B = np.array([[0], [1 / M], [0], [-1 / (M * length)]])
    return place_poles(A, B, poles).gain_matrix[0]
