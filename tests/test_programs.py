from dataclasses import replace

import numpy as np
import pytest

from control.pd import PDController
from experiments.common import report_params
from experiments.motion import (DISTANCE, DURATION, END_LENGTH, RAMP, make_program_commands,
                                run_pd, run_program, trapezoid, wind_gust, zv_program)


@pytest.mark.parametrize('shaped', [False, True])
def test_program_integrates_exactly_to_rest_at_target(shaped):
    omega = np.sqrt(9.81 / 10)
    delay = np.pi / omega if shaped else 0
    program = trapezoid(DISTANCE, DURATION - delay, RAMP)
    if shaped:
        program = zv_program(program, omega)
    edges = np.array(program.edges)
    weights = np.array(program.levels) * np.diff(edges)
    assert program.duration == pytest.approx(DURATION)
    assert weights.sum() == pytest.approx(0)
    assert weights @ (program.duration - (edges[1:] + edges[:-1]) / 2) == pytest.approx(DISTANCE)


def test_force_program_replays_only_the_nominal_model():
    params = report_params()
    program = trapezoid(DISTANCE, DURATION, RAMP)
    kinematic = make_program_commands(program, params, END_LENGTH, mode='kinematic', until=28)
    force = make_program_commands(program, params, END_LENGTH, until=28)
    t, reference = run_program(kinematic, params)
    tf, replay = run_program(force, params)
    np.testing.assert_array_equal(t, tf)
    np.testing.assert_allclose(replay, reference, atol=2e-4, rtol=0)
    heavier = replace(params, load_mass=1.3 * params.load_mass)
    _, perturbed_kinematic = run_program(kinematic, heavier)
    _, perturbed_force = run_program(force, heavier)
    np.testing.assert_array_equal(perturbed_kinematic, reference)
    assert abs(perturbed_force[-1, 0] - DISTANCE) > 1


def test_pd_handles_lighter_load_and_gust_with_nominal_observations():
    params = report_params()
    controller = PDController(params, DISTANCE, END_LENGTH)
    plant = replace(params, load_mass=0.7 * params.load_mass)
    _, states = run_pd(controller, plant, 44, wind=wind_gust)
    np.testing.assert_allclose(states[-1], [DISTANCE, 0, 0, 0, END_LENGTH, 0],
                               atol=0.02, rtol=0)
