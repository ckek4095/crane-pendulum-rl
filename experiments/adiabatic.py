import matplotlib.pyplot as plt
import numpy as np

from crane.integrators import integrate_fixed, rk4_step
from crane.model import dynamics
from experiments.common import report_params, save_figure


def swing_action(states, params):
    states = np.asarray(states, dtype=float)
    angle, rate, length = states[..., 2], states[..., 3], states[..., 4]
    kinetic = 0.5 * params.load_mass * (length * rate)**2
    potential = 2 * params.load_mass * params.gravity * length * np.sin(angle / 2)**2
    return (kinetic + potential) / np.sqrt(params.gravity / length)


def adiabatic_trajectory(params):
    duration, length_change = 120.0, -4.0
    times = np.linspace(0, duration, 3001)
    initial = [0.0, 0.0, 0.06, 0.0, params.length, 0.0]

    def rhs(t, state):
        u = t / duration
        hoist = 60 * length_change / duration**2 * u * (1 - u) * (1 - 2 * u)
        return dynamics(state, 0.0, params, hoist_acceleration=hoist, mode='kinematic')

    return times, integrate_fixed(rk4_step, rhs, times, initial)


def _turning_points(times, states):
    rates = states[:, 3]
    brackets = np.flatnonzero(np.signbit(rates[:-1]) != np.signbit(rates[1:]))
    fractions = -rates[brackets] / (rates[brackets + 1] - rates[brackets])
    peak_times = times[brackets] + fractions * np.diff(times)[brackets]
    peaks = states[brackets] + fractions[:, None] * (states[brackets + 1] - states[brackets])
    return peak_times, peaks


def main():
    params = report_params()
    times, states = adiabatic_trajectory(params)
    action = swing_action(states, params)
    normalized = action / action[0]
    deviation = normalized - 1
    peak_times, peaks = _turning_points(times, states)
    peak_proxy = (peaks[:, 4] / states[0, 4])**1.5 * (peaks[:, 2] / states[0, 2])**2

    fig, (length_ax, action_ax, deviation_ax) = plt.subplots(
        3, 1, figsize=(8, 6.5), sharex=True, constrained_layout=True)
    fig.suptitle('Kinematic mode: cart at rest, slow hoisting')
    length_ax.plot(times, states[:, 4])
    length_ax.set_ylabel('Cable length (m)')
    action_ax.plot(times, normalized, label=r'$J/J_0$')
    action_ax.plot(peak_times, peak_proxy, 'o', ms=3, label=r'Normalized $l^{3/2}\theta_{\rm peak}^2$')
    action_ax.set_ylabel('Normalized action')
    action_ax.legend(loc='upper right')
    deviation_ax.plot(times, deviation)
    deviation_ax.set(xlabel='Time (s)', ylabel=r'$J/J_0-1$')
    for ax in (length_ax, action_ax, deviation_ax):
        ax.grid(True, alpha=0.25)
    print(f'Adiabatic action: max |J/J0 - 1| = {np.max(np.abs(deviation)):.6g}, '
          f'final deviation = {deviation[-1]:.6g}, '
          f'max peak proxy deviation = {np.max(np.abs(peak_proxy - 1)):.6g}')
    print(save_figure(fig, 'adiabatic.png'))


if __name__ == '__main__':
    main()
