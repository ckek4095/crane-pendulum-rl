from dataclasses import replace

import matplotlib.pyplot as plt
import numpy as np

from control.pd import PDController
from crane.model import InadmissibleMotion
from experiments.common import report_params, save_figure
from experiments.motion import (DISTANCE, END_LENGTH, comparison_programs, make_program_commands,
                                no_wind, residual_sway, run_pd, run_program, wind_gust)


HORIZON = 44.0
SWAY_START = 36.0
CASES = (
    ('Nominal', 1.0, no_wind),
    ('Mass −30%', 0.7, no_wind),
    ('Mass +30%', 1.3, no_wind),
    ('Gust', 1.0, wind_gust),
    ('Mass −30%\n+ gust', 0.7, wind_gust),
    ('Mass +30%\n+ gust', 1.3, wind_gust),
)


def _measure(mode, label, simulate):
    metrics = []
    for case, scale, wind in CASES:
        case = ' '.join(case.splitlines())
        try:
            times, states = simulate(scale, wind)
        except InadmissibleMotion as error:
            print(f'{mode}, {label}, {case}: inadmissible: {error}')
            metrics.append((np.nan, np.nan))
            continue
        sway = residual_sway(times, states, SWAY_START)
        miss = states[-1, 0] - DISTANCE
        metrics.append((sway, abs(miss)))
        print(f'{mode}, {label}, {case}: sway {sway:.6g} deg, x error {miss:+.5g} m')
    return np.array(metrics)


def measure(params):
    programs = comparison_programs(params, END_LENGTH)
    results = {}
    for mode in ('kinematic', 'force'):
        results[mode] = {}
        for label, program in programs.items():
            schedule = make_program_commands(program, params, END_LENGTH, mode=mode, until=HORIZON)

            def simulate(scale, wind):
                plant = replace(params, load_mass=params.load_mass * scale)
                return run_program(schedule, plant, wind=wind)

            results[mode][label] = _measure(mode, label, simulate)

    controller = PDController(params, DISTANCE, END_LENGTH)

    def simulate_pd(scale, wind):
        plant = replace(params, load_mass=params.load_mass * scale)
        return run_pd(controller, plant, HORIZON, wind=wind)

    results['force']['PD'] = _measure('force', 'PD', simulate_pd)
    return results


def main():
    results = measure(report_params())
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5))
    fig.subplots_adjust(left=0.08, right=0.97, top=0.84, bottom=0.13, hspace=0.45, wspace=0.23)
    fig.suptitle('Stress test: 30 m transfer, cable 10 → 12 m, gust up to 3.3 kN')
    positions = np.arange(len(CASES))
    width = 0.19
    metrics = (f'Peak sway in {SWAY_START:g}–{HORIZON:g} s (deg)',
               f'Absolute cart error at {HORIZON:g} s (m)')
    for row, (mode, programs) in enumerate(results.items()):
        for col, (ax, title) in enumerate(zip(axes[row], metrics)):
            ax.set_title(f'{mode.capitalize()} mode: {title}', fontsize=11)
            if mode == 'kinematic' and col == 1:
                maximum = np.nanmax(np.stack(tuple(programs.values()))[..., 1])
                ax.set_axis_off()
                ax.text(0.5, 0.48, 'Cart acceleration is prescribed.\n'
                        f'Maximum final position error: {maximum:.2g} m.',
                        ha='center', va='center', transform=ax.transAxes)
                continue
            for i, (label, values) in enumerate(programs.items()):
                centers = positions + (i - (len(programs) - 1) / 2) * width
                bars = ax.bar(centers, values[:, col], width, label=label)
                rejected = np.isnan(values[:, col])
                ax.plot(centers[rejected], np.zeros(rejected.sum()), 'x', clip_on=False,
                        color=bars[0].get_facecolor())
            ax.set_xticks(positions, [name.replace('Mass ', '') for name, _, _ in CASES], fontsize=9)
            ax.set_yscale('symlog', linthresh=0.01)
            ax.margins(y=0.12)
            ax.set_ylim(bottom=0)
            ax.grid(True, axis='y', alpha=0.25)
    handles, labels = axes[1, 0].get_legend_handles_labels()
    fig.legend(handles, labels, ncols=4, loc='upper center', bbox_to_anchor=(0.5, 0.94), frameon=False)
    fig.supxlabel('× = model rejected the trajectory; vertical scale is symmetric logarithmic.',
                  y=0.025, fontsize=10)
    print(save_figure(fig, 'stress.png'))


if __name__ == '__main__':
    main()
