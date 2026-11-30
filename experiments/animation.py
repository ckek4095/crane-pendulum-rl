import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter

from control.pd import PDController
from experiments.common import figure_path, report_params
from experiments.motion import DISTANCE, DURATION, END_LENGTH, RAMP, make_program_commands, run_pd, run_program, trapezoid


def main():
    params = report_params()
    until = 39
    plan = trapezoid(DISTANCE, DURATION, RAMP)
    schedule = make_program_commands(plan, params, END_LENGTH, until=until)
    controller = PDController(params, DISTANCE, END_LENGTH)
    trajectories = (run_program(schedule, params), run_pd(controller, params, until))
    times = np.linspace(0, until, 131)
    traces = [np.column_stack([np.interp(times, ts, ys[:, col]) for col in (0, 2, 4)])
              for ts, ys in trajectories]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), constrained_layout=True)
    fig.suptitle('Force mode: same crane, drive limits and target')
    artists = []
    for ax, label in zip(axes, ('Trapezoid (open-loop force replay)', 'PD (cart and winch feedback)')):
        ax.set(title=label, xlim=(-2, 34), ylim=(-14, 2.5), xlabel='Position (m)')
        ax.set_aspect('equal', adjustable='box')
        ax.axhline(0, color='0.5')
        ax.axvline(DISTANCE, color='0.65', linestyle='--')
        cart, = ax.plot([], [], 's', ms=10)
        cable, = ax.plot([], [], color='0.35')
        cargo, = ax.plot([], [], 'o', ms=9)
        status = ax.text(0.02, 0.04, '', transform=ax.transAxes)
        artists.append((cart, cable, cargo, status))
    axes[0].set_ylabel('Height relative to rail (m)')

    def update(i):
        for trace, (cart, cable, cargo, status) in zip(traces, artists):
            x, theta, length = trace[i]
            cargo_x, cargo_y = x + length * np.sin(theta), -length * np.cos(theta)
            cart.set_data([x], [0])
            cable.set_data([x, cargo_x], [0, cargo_y])
            cargo.set_data([cargo_x], [cargo_y])
            status.set_text(f't = {times[i]:4.1f} s   |   sway {np.rad2deg(theta):+.1f}°')
        return [artist for group in artists for artist in group]

    path = figure_path('comparison.gif')
    movie = FuncAnimation(fig, update, frames=len(times), interval=80, blit=True)
    movie.save(path, writer=PillowWriter(fps=12), dpi=80)
    plt.close(fig)
    print(path)


if __name__ == '__main__':
    main()
