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
        if t + h <= t:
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


def integrate_adaptive(rhs, t_span, initial, h_initial, *, atol=1e-8, rtol=1e-6,
                       max_step=np.inf, max_steps=100_000):
    start, end = map(float, t_span)
    if not np.isfinite([start, end]).all() or end < start:
        raise ValueError('Expected a finite, nondecreasing time span')
    if not np.isfinite([h_initial, atol, rtol]).all() or h_initial <= 0 or atol <= 0 or rtol < 0:
        raise ValueError('Expected positive h_initial and atol, and nonnegative rtol')
    if np.isnan(max_step) or max_step <= 0:
        raise ValueError('max_step must be positive')
    if not isinstance(max_steps, (int, np.integer)) or max_steps <= 0:
        raise ValueError('max_steps must be a positive integer')
    state = np.asarray(initial, dtype=float)
    if state.size == 0 or not np.isfinite(state).all():
        raise ValueError('Initial state must be nonempty and finite')

    def bounded_rhs(t, y):
        return rhs(min(t, end), y)

    time, h = start, h_initial
    times, states = [time], [state]
    for _ in range(max_steps):
        if time == end:
            break
        remaining = end - time
        trial = min(h, max_step, remaining)
        state, used, h = adaptive_step(bounded_rhs, time, state, trial, atol=atol, rtol=rtol)
        time = end if used == remaining else min(time + used, end)
        times.append(time)
        states.append(state)
    if time != end:
        raise RuntimeError('Adaptive integration exceeded max_steps before reaching the endpoint')
    return np.asarray(times), np.stack(states)
