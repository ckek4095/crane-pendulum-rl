import matplotlib.pyplot as plt
import numpy as np

from control.shooting import minimum_time, shoot_switch_times
from experiments.common import report_params, save_figure
from experiments.motion import DISTANCE, DURATION, END_LENGTH


GUESSES = {
    2: ((4, 18), (6, 16), (9, 17)),
    3: ((3, 11, 19), (5.5, 11, 16.5), (2, 9, 17)),
    4: ((3, 6, 15, 19), (2, 6.5, 16, 20), (5.5, 9, 13, 17)),
    6: ((1, 2, 10, 16, 18, 21), (0.5, 1, 13, 15, 16, 21), (2, 4, 6, 13, 18, 20)),
}


def main():
    params = report_params()
    max_acceleration = 0.5
    lower_bound = minimum_time(DISTANCE, params.max_cart_speed, max_acceleration)
    print(f'Cart speed/acceleration lower bound: {lower_bound:g} s; selected {DURATION:g} s')
    fig, (counts, solutions) = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    totals = []
    for count, guesses in GUESSES.items():
        levels = np.linspace(max_acceleration, -max_acceleration, count + 1)
        converged = 0
        for i, guess in enumerate(guesses, start=1):
            try:
                switches = shoot_switch_times(DISTANCE, DURATION, params.length, END_LENGTH,
                                             levels, params, guess=guess, steps_per_segment=20,
                                             max_iterations=12)
                switches = shoot_switch_times(DISTANCE, DURATION, params.length, END_LENGTH,
                                             levels, params, guess=switches, max_iterations=6)
            except (ValueError, RuntimeError) as error:
                print(f'{count} switches, start {i}: {error}')
                continue
            converged += 1
            print(f'{count} switches, start {i}: {np.round(switches, 5)} s')
            if count == 6:
                solutions.plot(switches, [i] * count, 'o')
        totals.append(converged)
    columns = counts.bar(list(GUESSES), totals)
    counts.bar_label(columns, labels=[f'{n}/3' for n in totals])
    counts.set(xticks=list(GUESSES), ylim=(0, 3.5), ylabel='Accepted Newton solutions',
               xlabel='Number of switches', title='Convergence for three initial guesses')
    solutions.set(xlim=(0, DURATION), yticks=range(1, 4), xlabel='Switch time (s)',
                  ylabel='Initial guess', title='Distinct solutions with six switches')
    for ax in (counts, solutions):
        ax.grid(True, alpha=0.25)
    fig.suptitle('Kinematic mode: shooting over a 30 m maneuver in 22 s')
    print(save_figure(fig, 'shooting_study.png'))


if __name__ == '__main__':
    main()
