import numpy as np
from numpy import float64 as f64
from numpy.typing import NDArray
from scipy.integrate import odeint
import matplotlib.pyplot as plt

from dataclasses import dataclass
from typing import Callable

from parameters import SimulationParameters


def main():
    print("starting simulation")

    # simulator parameters

    # init state
    x0, y0, psi0, v0 = 0, 0, deg2rad(45), 1

    X0 = np.array([x0, y0, psi0, v0])

    sim_param = SimulationParameters.from_default()

    print(sim_param)


def dyn_base(X: NDArray[f64], t, params: SimulationParameters) -> NDArray[f64]:
    _, _, psi, v = X
    x_dot = v * np.sin(psi, dtype=f64)
    y_dot = v * np.cos(psi, dtype=f64)
    psi_dot = 0
    v_dot = 0
    return np.array([x_dot, y_dot, psi_dot, v_dot], dtype=f64)


def dyn_forces_ext(X: NDArray[f64], t, params: SimulationParameters):
    pass


def deg2rad(alpha):
    rate = 2 * np.pi / 360
    return alpha * rate


def commande_couple(
    X: NDArray[f64],
    t: f64,
    params: SimulationParameters,
) -> tuple[f64, f64]:
    x, y, v, psi = X

    # simulation parameters
    x_r, y_r = params.command.trajectory
    lam_x, lam_y = params.command.lam
    mu_x, mu_y = params.command.mu
    dt = params.time.step

    xdot_r = derive(x_r, dt)
    ydot_r = derive(y_r, dt)
    xddot_r = derive(xdot_r, dt)
    yddot_r = derive(ydot_r, dt)

    e_x = x - x_r(t)
    e_y = y - y_r(t)
    edot_x = v * np.cos(psi) - xdot_r(t)
    edot_y = v * np.sin(psi) - ydot_r(t)

    ax = xddot_r(t) - mu_x * edot_x(t) - lam_x * e_x(t)
    ay = yddot_r(t) - mu_y * edot_y(t) - lam_y * e_y(t)

    a_fwd = ax * np.cos(-psi) - ay * np.sin(-psi)
    a_lat = ax * np.sin(-psi) - ay * np.cos(-psi)

    C_m = a_fwd * params.car.mass
    delta = np.arctan(params.car.length * a_lat / (v * v))

    return (C_m, delta)


def derive(f: Callable[[f64], f64], dt: f64) -> Callable[[f64], f64]:
    def fdot(t: f64) -> f64:
        return (f(t) - f(t - dt)) / dt

    return fdot


if __name__ == "__main__":
    main()
