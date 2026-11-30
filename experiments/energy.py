import matplotlib.pyplot as plt
import numpy as np

from crane.integrators import euler_step, integrate_fixed, rk4_step
from crane.model import dynamics, energy
from experiments.common import report_params, save_figure


def main():
    params = report_params()
    initial = np.array([0.0, 0.0, 0.1, 0.0])
    times = np.linspace(0, 30, 1501)

    def rhs(t, state):
        return dynamics(state, 0.0, params, mode='kinematic')

    fig, axes = plt.subplots(2, 1, figsize=(8, 5), sharex=True, constrained_layout=True)
    fig.suptitle('Kinematic mode: cart at rest, fixed cable, no wind')
    fig.supylabel(r'$(E-E_0)/E_0$')
    for ax, (step, label) in zip(axes, [(euler_step, 'Euler'), (rk4_step, 'RK4')]):
        states = integrate_fixed(step, rhs, times, initial)
        values = np.array([energy(state, params) for state in states])
        drift = (values - values[0]) / values[0]
        ax.plot(times, drift, label=label)
        ax.grid(True, alpha=0.25)
        ax.legend()
        print(f'{label}: E0 = {values[0]:.6g} J, max |relative drift| = {np.max(np.abs(drift)):.6g}')
    axes[-1].set_xlabel('Time (s)')
    print(save_figure(fig, 'energy.png'))


if __name__ == '__main__':
    main()
