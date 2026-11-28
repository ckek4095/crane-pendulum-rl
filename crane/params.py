from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class CraneParams:
    cart_mass: float = 5.0
    load_mass: float = 1.0
    length: float = 1.0
    gravity: float = 9.81
    cart_drag: float = 0.0
    max_force: float | None = None
    max_cart_speed: float | None = None
    max_cart_acceleration: float | None = None
    max_hoist_speed: float | None = None
    max_hoist_acceleration: float | None = None
    min_length: float | None = None
    max_length: float | None = None

    def __post_init__(self):
        if not all(isfinite(value) and value > 0 for value in (
            self.cart_mass, self.load_mass, self.length, self.gravity
        )):
            raise ValueError('Masses, length and gravity must be finite and positive')
        if not isfinite(self.cart_drag) or self.cart_drag < 0:
            raise ValueError('Cart drag must be finite and nonnegative')
        limits = (self.max_force, self.max_cart_speed, self.max_cart_acceleration,
                  self.max_hoist_speed, self.max_hoist_acceleration,
                  self.min_length, self.max_length)
        if any(value is not None and (not isfinite(value) or value <= 0) for value in limits):
            raise ValueError('Configured limits must be finite and positive')
        if (self.min_length is not None and self.max_length is not None
                and self.min_length > self.max_length):
            raise ValueError('Minimum length exceeds maximum length')
