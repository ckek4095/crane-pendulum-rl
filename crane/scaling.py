from dataclasses import dataclass
from math import sqrt

import numpy as np

from .params import CraneParams


@dataclass(frozen=True)
class CraneScaling:
    params: CraneParams

    @property
    def length(self):
        return self.params.length

    @property
    def time(self):
        return sqrt(self.length / self.params.gravity)

    @property
    def mass(self):
        return self.params.cart_mass + self.params.load_mass

    @property
    def velocity(self):
        return self.length / self.time

    @property
    def acceleration(self):
        return self.params.gravity

    @property
    def force(self):
        return self.mass * self.acceleration

    def to_dimensionless_time(self, time):
        return np.asarray(time, dtype=float) / self.time

    def to_physical_time(self, time):
        return np.asarray(time, dtype=float) * self.time

    def _state_scale(self, state):
        if state.ndim == 0 or state.shape[-1] not in (4, 6):
            raise ValueError('Expected a state with 4 or 6 components on the last axis')
        scales = (self.length, self.velocity, 1.0, 1.0 / self.time)
        if state.shape[-1] == 6:
            scales += (self.length, self.velocity)
        return scales

    def to_dimensionless_state(self, state):
        state = np.asarray(state, dtype=float)
        return state / self._state_scale(state)

    def to_physical_state(self, state):
        state = np.asarray(state, dtype=float)
        return state * self._state_scale(state)

    def _command_scale(self, mode):
        if mode == 'force':
            return self.force
        if mode == 'kinematic':
            return self.acceleration
        raise ValueError("mode must be 'force' or 'kinematic'")

    def to_dimensionless_inputs(self, command, *, hoist_acceleration=0.0, wind_force=0.0,
                                mode='force'):
        return (command / self._command_scale(mode), hoist_acceleration / self.acceleration,
                wind_force / self.force)

    def to_physical_inputs(self, command, *, hoist_acceleration=0.0, wind_force=0.0,
                           mode='force'):
        return (command * self._command_scale(mode), hoist_acceleration * self.acceleration,
                wind_force * self.force)

    def to_dimensionless_params(self):
        p = self.params

        def limit(value, scale):
            return None if value is None else value / scale

        return CraneParams(
            cart_mass=p.cart_mass / self.mass, load_mass=p.load_mass / self.mass,
            length=1.0, gravity=1.0, cart_drag=p.cart_drag * self.time / self.mass,
            max_force=limit(p.max_force, self.force),
            max_cart_speed=limit(p.max_cart_speed, self.velocity),
            max_cart_acceleration=limit(p.max_cart_acceleration, self.acceleration),
            max_hoist_speed=limit(p.max_hoist_speed, self.velocity),
            max_hoist_acceleration=limit(p.max_hoist_acceleration, self.acceleration),
            min_length=limit(p.min_length, self.length),
            max_length=limit(p.max_length, self.length),
        )
