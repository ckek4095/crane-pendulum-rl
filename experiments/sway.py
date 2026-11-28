import matplotlib.pyplot as plt
import numpy as np

from control.zv import shape_command
from crane.integrators import integrate_fixed, rk4_step
from crane.model import dynamics
from crane.params import CraneParams


def main():
    params = CraneParams(cart_mass=5000, load_mass=10000, length=10,
                         max_cart_speed=3, max_cart_acceleration=0.5)
    duration, distance = 22, 30
    omega = np.sqrt(params.gravity / params.length)
    times = np.linspace(0, duration + np.pi / omega + 10, 2001)

    def acceleration(t):
        if not 0 <= t <= duration:
            return 0.0
        return 2 * np.pi * distance / duration**2 * np.sin(2 * np.pi * t / duration)

    shaped = shape_command(acceleration, omega)
    initial = np.array([0, 0, 0, 0, params.length, 0])
    for command, label in [(acceleration, 'Original acceleration'), (shaped, 'ZV-shaped acceleration')]:
        def rhs(t, state):
            return dynamics(state, command(t), params, mode='kinematic')

        states = integrate_fixed(rk4_step, rhs, times, initial)
        plt.plot(times, np.rad2deg(states[:, 2]), label=label)
    plt.title('Kinematic cart mode, fixed cable length')
    plt.xlabel('Time (s)')
    plt.ylabel('Load angle (deg)')
    plt.legend()
    plt.savefig('sway.png', bbox_inches='tight')


if __name__ == '__main__':
    main()
