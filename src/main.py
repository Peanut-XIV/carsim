import numpy as np
from numpy import float64 as f64
from numpy.typing import NDArray
from scipy.integrate import odeint
import matplotlib.pyplot as plt

from dataclasses import dataclass


@dataclass
class SimulationParameters:
    t_i: f64
    t_f: f64
    h: f64


def main():
    print("starting simulation")

    # simulator parameters

    # init state
    x0, y0, psi0, v0 = 0, 0, deg2rad(45), 1

    X0 = np.array([x0, y0, psi0, v0])


def dyn_base(X: NDArray[f64], t, params=None):
    _, _, psi, v = X
    x_dot = v * np.sin(psi)
    y_dot = v * np.cos(psi)
    psi_dot = 0
    v_dot = 0
    return np.array([x_dot, y_dot, psi_dot, v_dot])


def deg2rad(alpha):
    rate = 2 * np.pi / 360
    return alpha * rate


if __name__ == "__main__":
    main()
