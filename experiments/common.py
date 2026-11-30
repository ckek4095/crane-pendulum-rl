from pathlib import Path

import matplotlib.pyplot as plt

from crane.params import CraneParams


FIGURES = Path(__file__).resolve().parents[1] / 'figures'


def report_params():
    return CraneParams(cart_mass=5000, load_mass=10000, length=10, cart_drag=200,
                       max_force=20000, max_cart_speed=3, max_cart_acceleration=0.8,
                       max_hoist_speed=1, max_hoist_acceleration=0.5,
                       min_length=5, max_length=25)


def figure_path(name):
    FIGURES.mkdir(exist_ok=True)
    return FIGURES / name


def save_figure(figure, name):
    path = figure_path(name)
    figure.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(figure)
    return path
