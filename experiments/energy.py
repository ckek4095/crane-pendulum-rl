import matplotlib.pyplot as plt
import numpy as np

from crane.integrators import euler_step, integrate_fixed, rk4_step
from crane.model import dynamics, energy
from crane.params import CraneParams


def main():
    params = CraneParams()
    initial = np.array([0.0, 0.0, 0.3, 0.0])
    times = np.linspace(0, 10, 501)

    def rhs(t, state):
        return dynamics(state, 0.0, params)

    for step, label in [(euler_step, 'Euler'), (rk4_step, 'RK4')]:
        states = integrate_fixed(step, rhs, times, initial)
        values = np.array([energy(state, params) for state in states])
        plt.plot(times, values - values[0], label=label)
    plt.title('Force-driven cart (zero force), fixed cable length')
    plt.xlabel('Time (s)')
    plt.ylabel('Energy drift (J)')
    plt.legend()
    plt.savefig('energy.png', bbox_inches='tight')


if __name__ == '__main__':
    main()
