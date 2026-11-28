import numpy as np


def zv_shaper(omega):
    if not np.isfinite(omega) or omega <= 0:
        raise ValueError('omega must be finite and positive')
    return np.array([0.0, np.pi / omega]), np.array([0.5, 0.5])


def crane_frequency(params):
    return np.sqrt(params.gravity / params.length * (1 + params.load_mass / params.cart_mass))


def shape_command(command, omega):
    delays, weights = zv_shaper(omega)

    def shaped(t):
        return sum(weight * command(t - delay) for delay, weight in zip(delays, weights)
                   if t >= delay)

    return shaped
