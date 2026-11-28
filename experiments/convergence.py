import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp

from crane.integrators import euler_step, integrate_fixed, rk4_step
from crane.model import dynamics
from crane.params import CraneParams


def main():
    params = CraneParams()
    initial = np.array([0.0, 0.0, 0.3, 0.0])

    def rhs(t, state):
        return dynamics(state, np.sin(t), params)

    reference = solve_ivp(rhs, (0, 4), initial, method='DOP853', atol=1e-13, rtol=1e-12)
    if not reference.success:
        raise RuntimeError(reference.message)
    counts = np.array([40, 80, 160, 320, 640])
    for step, label in [(euler_step, 'Euler'), (rk4_step, 'RK4')]:
        errors = []
        for n in counts:
            states = integrate_fixed(step, rhs, np.linspace(0, 4, n + 1), initial)
            errors.append(np.linalg.norm(states[-1] - reference.y[:, -1], np.inf))
        plt.loglog(4 / counts, errors, 'o-', label=label)
    plt.title('Force-driven cart, fixed cable length')
    plt.xlabel('Step size (s)')
    plt.ylabel('Final state error (infinity norm)')
    plt.legend()
    plt.savefig('convergence.png', bbox_inches='tight')


if __name__ == '__main__':
    main()
