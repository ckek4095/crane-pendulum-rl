import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp

from crane.integrators import euler_step, integrate_adaptive, integrate_fixed, rk4_step
from crane.model import dynamics
from crane.scaling import CraneScaling
from experiments.common import report_params, save_figure


GUST_TIME = 6.0


def _fixed_inputs(t):
    return 350 * np.sin(0.8 * t), 0.0, 0.0


def _variable_inputs(t):
    wind = 500 * np.sin(0.8 * t) + 1600 * np.exp(-((t - GUST_TIME) / 0.45)**2)
    return 0.16 * np.sin(0.65 * t), 0.3 * np.cos(0.5 * t), wind


def _scaled_rhs(scaling, inputs, mode):
    params = scaling.to_dimensionless_params()

    def rhs(t, state):
        command, hoist, wind = inputs(scaling.to_physical_time(t))
        command, hoist, wind = scaling.to_dimensionless_inputs(
            command, hoist_acceleration=hoist, wind_force=wind, mode=mode)
        return dynamics(state, command, params, hoist_acceleration=hoist, wind_force=wind, mode=mode)

    return rhs


def _plot_convergence(ax, title, rhs, t_span, initial, reference, scaling):
    counts = np.array([160, 320, 640, 1280, 2560])
    sizes = scaling.to_physical_time(t_span[1] - t_span[0]) / counts
    for step, label, order in [(euler_step, 'Euler', 1), (rk4_step, 'RK4', 4)]:
        errors = []
        for n in counts:
            times = np.linspace(*t_span, n + 1)
            states = integrate_fixed(step, rhs, times, initial)
            errors.append(np.max(np.abs(states - reference.sol(times).T)))
        slope, intercept = np.polyfit(np.log10(sizes), np.log10(errors), 1)
        fit = 10**intercept * sizes**slope
        points, = ax.loglog(sizes, errors, 'o', label=f'{label}: fit p = {slope:.2f}')
        color = points.get_color()
        ax.loglog(sizes, fit, '--', color=color)
        h0, h1 = sizes[-3], sizes[-4]
        base = 2 * fit[-4]
        top = base * (h1 / h0)**order
        ax.loglog([h0, h1, h1, h0], [base, base, top, base], color=color, linewidth=1)
        ax.annotate(f'{order}:1', (h1, np.sqrt(base * top)), xytext=(4, 0),
                    textcoords='offset points', va='center', color=color)
        print(f'{title}, {label}: p = {slope:.5f}, finest error = {errors[-1]:.3g}')
    ax.set(title=title, xlabel='Step size (s)', ylabel='Maximum scaled state error (infinity norm)')
    ax.set_xticks(sizes[::-1], [f'{size:.4g}' for size in sizes[::-1]])
    ax.set_xticks([], minor=True)
    ax.grid(True, which='both', alpha=0.25)
    ax.legend()


def _plot_adaptive_steps(rhs, t_span, initial, reference, scaling):
    times, states = integrate_adaptive(rhs, t_span, initial, scaling.to_dimensionless_time(0.8),
                                       atol=1e-9, rtol=1e-7,
                                       max_step=scaling.to_dimensionless_time(0.75))
    error = np.max(np.abs(states - reference.sol(times).T))
    physical_times = scaling.to_physical_time(times)
    steps = np.diff(physical_times)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.stairs(steps, physical_times, baseline=None, label='Accepted RK4 steps')
    ax.axvline(GUST_TIME, color='0.4', linestyle='--', label='Wind gust peak')
    ax.set(title='Kinematic mode: variable cable and wind', xlabel='Time (s)',
           ylabel='Accepted step size (s)')
    ax.grid(True, alpha=0.25)
    ax.legend()
    path = save_figure(fig, 'adaptive_steps.png')
    print(f'Adaptive RK4: {steps.size} steps, h = {steps.min():.4g}–{steps.max():.4g} s, '
          f'maximum scaled error = {error:.3g}; {path}')


def main():
    scaling = CraneScaling(report_params())
    cases = (
        ('Force mode: fixed cable', 'force', 8.0, (0, 0, 0.014, 0), _fixed_inputs),
        ('Kinematic mode: variable cable and wind', 'kinematic', 14.0,
         (0, 0, 0.03, -0.005, scaling.length, 0), _variable_inputs),
    )
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), constrained_layout=True)
    for ax, (title, mode, duration, initial, inputs) in zip(axes, cases):
        rhs = _scaled_rhs(scaling, inputs, mode)
        scaled_initial = scaling.to_dimensionless_state(initial)
        t_span = (0, scaling.to_dimensionless_time(duration))
        reference = solve_ivp(rhs, t_span, scaled_initial, method='DOP853', dense_output=True,
                              atol=1e-15, rtol=3e-14)
        if not reference.success:
            raise RuntimeError(reference.message)
        _plot_convergence(ax, title, rhs, t_span, scaled_initial, reference, scaling)
        if mode == 'kinematic':
            _plot_adaptive_steps(rhs, t_span, scaled_initial, reference, scaling)
    print(save_figure(fig, 'convergence.png'))


if __name__ == '__main__':
    main()
