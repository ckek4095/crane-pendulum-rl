import matplotlib.pyplot as plt
import numpy as np

from experiments.common import report_params, save_figure
from experiments.motion import DISTANCE, DURATION, RAMP, trapezoid


def linear_angle(program, times, gravity, omega):
    changes = np.diff([0, *program.levels, 0])
    elapsed = np.maximum(np.asarray(times)[..., None] - program.edges, 0)
    return -np.sum(changes * (1 - np.cos(omega * elapsed)), axis=-1) / gravity


def main():
    params = report_params()
    omega = np.sqrt(params.gravity / params.length)
    delay = np.pi / omega
    program = trapezoid(DISTANCE, DURATION - delay, RAMP)
    times = np.linspace(0, 36, 1801)
    first = 0.5 * linear_angle(program, times, params.gravity, omega)
    second = 0.5 * linear_angle(program, times - delay, params.gravity, omega)
    fig, ax = plt.subplots(figsize=(9, 4), constrained_layout=True)
    ax.plot(times, np.rad2deg(first), label='Response to first half-command')
    ax.plot(times, np.rad2deg(second), label='Response to delayed half-command')
    ax.plot(times, np.rad2deg(first + second), label='Sum (ZV)', linewidth=2)
    ax.axvline(DURATION, color='0.4', linestyle='--', label='End of shaped command')
    ax.set(title=f'Linear kinematic model, cable 10 m: delay {delay:.2f} s',
           xlabel='Time (s)', ylabel='Load angle (deg)')
    ax.legend(loc='upper right')
    ax.grid(True, alpha=0.25)
    print(save_figure(fig, 'zv_phase.png'))


if __name__ == '__main__':
    main()
