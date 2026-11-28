import numpy as np


def euler_step(rhs, t, state, h):
    return state + h * rhs(t, state)


def rk4_step(rhs, t, state, h):
    k1 = rhs(t, state)
    k2 = rhs(t + h / 2, state + h * k1 / 2)
    k3 = rhs(t + h / 2, state + h * k2 / 2)
    k4 = rhs(t + h, state + h * k3)
    return state + h * (k1 + 2 * k2 + 2 * k3 + k4) / 6


def adaptive_step(rhs, t, state, h, *, atol=1e-8, rtol=1e-6):
    if not np.isfinite([t, h, atol, rtol]).all() or h <= 0 or atol <= 0 or rtol < 0:
        raise ValueError('Expected finite time, positive h and atol, and nonnegative rtol')
    for _ in range(100):
        if t + h / 2 <= t:
            break
        full = rk4_step(rhs, t, state, h)
        half = rk4_step(rhs, t, state, h / 2)
        fine = rk4_step(rhs, t + h / 2, half, h / 2)
        scale = atol + rtol * np.maximum(np.abs(state), np.abs(fine))
        error = np.max(np.abs(fine - full) / (15 * scale))
        if not np.isfinite(error):
            h *= 0.2
            continue
        factor = 5.0 if error == 0 else np.clip(0.9 * error**(-0.2), 0.2, 5.0)
        if error <= 1:
            return fine, h, float(h * factor)
        h *= factor
    raise RuntimeError('Could not accept an RK4 step')


def integrate_fixed(step, rhs, times, initial):
    states = [np.asarray(initial, dtype=float)]
    for t, end in zip(times[:-1], times[1:]):
        states.append(step(rhs, t, states[-1], end - t))
    return np.stack(states)
