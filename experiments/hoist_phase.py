import matplotlib.pyplot as plt
import numpy as np

from crane.integrators import integrate_fixed, rk4_step
from crane.model import dynamics
from experiments.adiabatic import swing_action
from experiments.common import report_params, save_figure
from experiments.motion import initial_state


def main():
    params = report_params()
    omega = np.sqrt(params.gravity / params.length)
    duration = 6 * 2 * np.pi / omega
    times = np.linspace(0, duration, 2201)
    initial = initial_state(params)
    initial[2] = 0.13
    modulation = 2 * omega
    envelope_rate = 2 * np.pi / duration
    fig, axes = plt.subplots(3, 1, figsize=(9, 7), sharex=True, constrained_layout=True)
    fig.suptitle('Kinematic mode: the phase of hoisting changes the sway')
    for sign, label in [(-1, 'Damping phase'), (0, 'Fixed cable'), (1, 'Pumping phase')]:
        def rhs(t, state):
            envelope = 0.5 * (1 - np.cos(envelope_rate * t))
            rate = 0.5 * envelope_rate * np.sin(envelope_rate * t)
            second = 0.5 * envelope_rate**2 * np.cos(envelope_rate * t)
            hoist = sign * 0.11 * ((second - modulation**2 * envelope) * np.sin(modulation * t)
                                   + 2 * modulation * rate * np.cos(modulation * t))
            return dynamics(state, 0, params, mode='kinematic', hoist_acceleration=hoist)

        states = integrate_fixed(rk4_step, rhs, times, initial)
        action = swing_action(states, params)
        axes[0].plot(times, states[:, 4], label=label)
        axes[1].plot(times, np.rad2deg(states[:, 2]), label=label)
        axes[2].plot(times, action / action[0], label=label)
        print(f'{label}: final swing action {action[-1] / action[0]:.5f} of initial')
    for ax, ylabel in zip(axes, ('Cable length (m)', 'Load angle (deg)', 'Swing action / initial')):
        ax.set_ylabel(ylabel)
        ax.grid(True, alpha=0.25)
    axes[0].legend(loc='upper right')
    axes[-1].set_xlabel('Time (s)')
    print(save_figure(fig, 'hoist_phase.png'))


if __name__ == '__main__':
    main()
