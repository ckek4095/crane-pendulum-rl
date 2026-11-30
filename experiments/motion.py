from dataclasses import dataclass
from math import ceil

import numpy as np

from control.shooting import hoist_profile, shoot_switch_times
from control.zv import shape_command, zv_shaper
from crane.integrators import integrate_fixed, rk4_step
from crane.model import drive_force_and_tension, dynamics


DISTANCE = 30.0
DURATION = 22.0
END_LENGTH = 12.0
RAMP = 4.0


@dataclass(frozen=True)
class AccelerationProgram:
    edges: tuple[float, ...]
    levels: tuple[float, ...]

    @property
    def duration(self):
        return self.edges[-1]

    def __call__(self, t):
        segment = np.searchsorted(self.edges, t, side='right') - 1
        return self.levels[segment] if 0 <= segment < len(self.levels) else 0.0


def trapezoid(distance, duration, ramp):
    if not np.isfinite([distance, duration, ramp]).all() or not 0 < ramp < duration / 2:
        raise ValueError('Expected a finite distance and ramp strictly inside (0, duration / 2)')
    a = distance / (ramp * (duration - ramp))
    return AccelerationProgram((0.0, ramp, duration - ramp, duration), (a, 0.0, -a))


def zv_program(program, omega):
    delays, _ = zv_shaper(omega)
    shaped = shape_command(program, omega)
    edges = tuple(np.unique([t + delay for delay in delays for t in program.edges]))
    levels = tuple(shaped((a + b) / 2) for a, b in zip(edges[:-1], edges[1:]))
    return AccelerationProgram(edges, levels)


def comparison_programs(params, end_length):
    omega = np.sqrt(params.gravity / params.length)
    baseline = trapezoid(DISTANCE, DURATION, RAMP)
    shorter = trapezoid(DISTANCE, DURATION - np.pi / omega, RAMP)
    levels = (0.5, 0.25, 0.0, -0.25, -0.5)
    guess = (0.5, 8, 14, 21.5) if end_length == params.length else (3, 6, 15, 19)
    switches = shoot_switch_times(DISTANCE, DURATION, params.length, end_length,
                                 levels, params, guess=guess)
    return {'Trapezoid': baseline, 'ZV': zv_program(shorter, omega),
            'Shooting': AccelerationProgram((0.0, *switches, DURATION), levels)}


def initial_state(params):
    return np.array([0.0, 0.0, 0.0, 0.0, params.length, 0.0])


def _grid(left, right, step):
    if not np.isfinite([left, right, step]).all() or not (right > left and step > 0):
        raise ValueError('Expected increasing finite interval and positive step')
    return np.linspace(left, right, ceil((right - left) / step) + 1)


@dataclass(frozen=True)
class CommandSchedule:
    edges: tuple[float, ...]
    segments: tuple
    mode: str

    def __call__(self, t):
        if t < self.edges[0] or t > self.edges[-1]:
            return 0.0, 0.0
        index = min(np.searchsorted(self.edges, t, side='right') - 1, len(self.segments) - 1)
        return self.segments[index](t)


def make_program_commands(program, params, end_length, *, mode='force', until=None, step=0.025):
    if mode not in ('force', 'kinematic'):
        raise ValueError("mode must be 'force' or 'kinematic'")
    until = program.duration if until is None else until
    if (not np.isfinite([until, step, end_length]).all() or until < program.duration
            or step <= 0 or end_length <= 0):
        raise ValueError('Expected a horizon covering the program and positive step and length')
    edges = program.edges if until == program.duration else (*program.edges, until)
    state = initial_state(params)
    segments = []

    def hoist(t):
        return hoist_profile(t, program.duration, params.length, end_length)[2]

    for left, right in zip(edges[:-1], edges[1:]):
        acceleration = program((left + right) / 2)
        if mode == 'kinematic':
            segments.append(lambda t, a=acceleration: (a, hoist(t)))
            continue

        def nominal_rhs(t, y):
            return dynamics(y, acceleration, params, mode='kinematic', hoist_acceleration=hoist(t))

        times = _grid(left, right, step)
        states = integrate_fixed(rk4_step, nominal_rhs, times, state)
        state = states[-1]
        forces = np.array([drive_force_and_tension(y, acceleration, params, mode='kinematic',
                                                  hoist_acceleration=hoist(t))[0]
                           for t, y in zip(times, states)])
        segments.append(lambda t, ts=times, fs=forces: (np.interp(t, ts, fs), hoist(t)))
    return CommandSchedule(edges, tuple(segments), mode)


def no_wind(t):
    return 0.0


def wind_gust(t):
    s = (t - 8.0) / 3.5
    return 3300 * np.sin(np.pi * s)**2 if 0 < s < 1 else 0.0


def run_program(schedule, params, *, wind=no_wind, step=0.04):
    state = initial_state(params)
    all_times, all_states = [[schedule.edges[0]]], [[state]]
    for left, right, command in zip(schedule.edges[:-1], schedule.edges[1:], schedule.segments):
        def rhs(t, y):
            value, hoist = command(t)
            return dynamics(y, value, params, mode=schedule.mode, hoist_acceleration=hoist,
                            wind_force=wind(t))

        times = _grid(left, right, step)
        states = integrate_fixed(rk4_step, rhs, times, state)
        state = states[-1]
        rhs(right, state)
        all_times.append(times[1:])
        all_states.append(states[1:])
    return np.concatenate(all_times), np.concatenate(all_states)


def run_pd(controller, params, until, *, wind=no_wind, step=0.04):
    times = _grid(0.0, until, step)
    states = np.empty((len(times), 6))
    states[0] = initial_state(params)
    controller.reset()
    for i, (left, right) in enumerate(zip(times[:-1], times[1:])):
        x, v, angle, omega, length, ld = states[i]
        force, hoist = controller.act((x - controller.x_target, v, length - controller.l_target,
                                       ld, angle, omega))

        def rhs(t, y):
            return dynamics(y, force, params, hoist_acceleration=hoist, wind_force=wind(t))

        states[i + 1] = rk4_step(rhs, left, states[i], right - left)
        rhs(right, states[i + 1])
    return times, states


def residual_sway(times, states, start):
    return np.rad2deg(np.max(np.abs(states[times >= start, 2])))
