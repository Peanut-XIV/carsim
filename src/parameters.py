import numpy as np
from numpy import float64 as f64
from numpy.typing import NDArray

from dataclasses import dataclass
from typing import Callable


@dataclass
class TimeParameters:
    """
    parameters regarding simulation time
    Should not be mutable.
    """

    start: f64
    stop: f64
    step: f64

    @classmethod
    def from_default(cls):
        param = cls(start=f64(0), stop=f64(60), step=f64(0.001))
        return param


@dataclass
class CarParameters:
    """
    parameters regarding the car's physical properties
    Should not be mutable.
    """

    length: f64
    mass: f64

    @classmethod
    def from_default(cls):
        param = cls(length=f64(0.5), mass=f64(1.5))
        return param


@dataclass
class EnvironmentParameters:
    """
    parameters regarding the external effects of the environment on the car
    Should not be mutable.
    """

    @classmethod
    def from_default(cls):
        param = cls()
        return param


@dataclass
class CommandParameters:
    """
    parameters regarding the car's trajectory and control loop.
    Should not be mutable.
    """

    trajectory: tuple[Callable[[f64], f64], Callable[[f64], f64]]
    mu: NDArray[f64]
    lam: NDArray[f64]

    @classmethod
    def from_default(cls):
        param = cls(
            trajectory=(x_ref, y_ref),
            mu=np.array([0.5, 0.5], dtype=f64),
            lam=np.array([0.5, 0.5], dtype=f64),
        )
        return param


@dataclass
class SimulationParameters:
    """
    all the parameters of the simulation.
    Should not be mutable.
    """

    time: TimeParameters
    car: CarParameters
    command: CommandParameters
    env: EnvironmentParameters

    @classmethod
    def from_default(cls):
        param = cls(
            time=TimeParameters.from_default(),
            car=CarParameters.from_default(),
            command=CommandParameters.from_default(),
            env=EnvironmentParameters.from_default(),
        )
        return param


def x_ref(t):
    return np.cos(t)


def y_ref(t):
    return np.sin(t)
