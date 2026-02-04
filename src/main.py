from typing import Callable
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


@dataclass
class CarParameters:
    length: f64
    mass: f64


def main():
    print("starting simulation")

    # simulator parameters

    # init state
    x0, y0, psi0, v0 = 0, 0, deg2rad(45), 1

    X0 = np.array([x0, y0, psi0, v0])


def dyn_base(X: NDArray[f64], t, params=None) -> NDArray[f64]:
    _, _, psi, v = X
    x_dot = v * np.sin(psi, dtype=f64)
    y_dot = v * np.cos(psi, dtype=f64)
    psi_dot = 0
    v_dot = 0
    return np.array([x_dot, y_dot, psi_dot, v_dot], dtype=f64)


def dyn_forces_ext(X: NDArray[f64], t, params=None):
    pass


def deg2rad(alpha):
    rate = 2 * np.pi / 360
    return alpha * rate


def x_ref(t):
    return np.cos(t)


def y_ref(t):
    return np.sin(t)


def commande_couple(
    x: f64,
    y: f64,
    v: f64,
    psi: f64,
    t: f64,
    dt: f64,
    x_r: Callable[[f64], f64],
    y_r: Callable[[f64], f64],
    lam_x: f64,
    lam_y: f64,
    mu_x: f64,
    mu_y: f64,
    M: f64,
    L: f64,
) -> tuple[f64, f64]:
    xdot_r = derive(x_r, dt)
    ydot_r = derive(y_r, dt)
    xddot_r = derive(xdot_r, dt)
    yddot_r = derive(ydot_r, dt)

    e_x = x - x_r(t)
    e_y = y - y_r(t)
    edot_x = v * np.cos(psi) - xdot_r(t)
    edot_y = v * np.sin(psi) - ydot_r(t)

    ax = xddot_r(t) - mu_x * xdot_r(t) - lam_x * x_r(t)
    ay = yddot_r(t) - mu_y * ydot_r(t) - lam_y * y_r(t)

    a_fwd = ax * np.cos(-psi) - ay * np.sin(-psi)
    a_lat = ax * np.sin(-psi) - ay * np.cos(-psi)

    C_m = a_fwd * M
    delta = np.arctan(L * a_lat / (v * v))

    return (C_m, delta)


def derive(f: Callable[[f64], f64], dt: f64) -> Callable[[f64], f64]:
    def fdot(t: f64) -> f64:
        return (f(t) - f(t - dt)) / dt

    return fdot


if __name__ == "__main__":
    main()
