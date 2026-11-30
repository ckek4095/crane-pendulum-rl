import matplotlib.pyplot as plt
import numpy as np

from experiments.common import report_params, save_figure
from experiments.motion import DURATION, END_LENGTH, comparison_programs, make_program_commands, run_program


def main():
    params = report_params()
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.5), constrained_layout=True)
    speed, length, angle, phase = axes.flat
    fig.suptitle('Kinematic mode: 30 m transfer and simultaneous hoisting')
    for label, program in comparison_programs(params, END_LENGTH).items():
        schedule = make_program_commands(program, params, END_LENGTH, mode='kinematic', until=36)
        times, states = run_program(schedule, params)
        theta = np.rad2deg(states[:, 2])
        speed.plot(times, states[:, 1], label=label)
        length.plot(times, states[:, 4], label=label)
        angle.plot(times, theta, label=label)
        phase.plot(theta, np.rad2deg(states[:, 3]), label=label)
    speed.set_ylabel('Cart velocity (m/s)')
    length.set_ylabel('Cable length (m)')
    angle.set_ylabel('Load angle (deg)')
    phase.set(xlabel='Load angle (deg)', ylabel='Angular velocity (deg/s)', title='Phase portrait')
    for ax in (speed, length, angle):
        ax.axvline(DURATION, color='0.4', linestyle='--')
        ax.set_xlabel('Time (s)')
    for ax in axes.flat:
        ax.grid(True, alpha=0.25)
    speed.legend()
    print(save_figure(fig, 'trajectory.png'))


if __name__ == '__main__':
    main()
