import matplotlib.pyplot as plt
import numpy as np

from experiments.common import report_params, save_figure
from experiments.motion import DURATION, END_LENGTH, comparison_programs, make_program_commands, residual_sway, run_program


def main():
    params = report_params()
    fig, axes = plt.subplots(2, 1, figsize=(9, 6.5), sharex=True, sharey=True,
                             constrained_layout=True)
    fig.suptitle('Kinematic mode: 30 m in 22 s, no wind')
    for ax, length in zip(axes, (params.length, END_LENGTH)):
        for label, program in comparison_programs(params, length).items():
            schedule = make_program_commands(program, params, length, mode='kinematic', until=36)
            times, states = run_program(schedule, params)
            residue = residual_sway(times, states, DURATION)
            ax.plot(times, np.rad2deg(states[:, 2]), label=f'{label}: {residue:.3g}° residual')
            print(f'Cable {params.length:g} -> {length:g} m, {label}: residual {residue:.6g} deg, '
                  f'x = {states[-1, 0]:.6f} m')
        ax.axvline(DURATION, color='0.4', linestyle='--')
        ax.set(title=f'Cable length: {params.length:g} → {length:g} m', ylabel='Load angle (deg)')
        ax.grid(True, alpha=0.25)
        ax.legend(loc='upper right')
    axes[-1].set_xlabel('Time (s)')
    print(save_figure(fig, 'sway.png'))


if __name__ == '__main__':
    main()
