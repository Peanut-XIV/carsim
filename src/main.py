import numpy as np
from numpy import float64 as f64, pi
from numpy.typing import NDArray
from scipy import integrate
from scipy.integrate import odeint
import matplotlib as mpl
import matplotlib.pyplot as plt

from dataclasses import dataclass
from typing import Callable

from parameters import SimulationParameters


def deg2rad(alpha):
    rate = 2 * np.pi / 360
    return alpha * rate


def main():
    print("starting simulation")

    # simulator parameters

    # init state

    SIM_PARAM.command.trajectory = (long_sin, long_cos)
    SIM_PARAM.command.mu = np.array([0, 0], dtype=f64)
    SIM_PARAM.command.lam = np.array([1.0, 1.0], dtype=f64)
    SIM_PARAM.time.start = f64(0)
    SIM_PARAM.time.step = f64(0.001)
    SIM_PARAM.time.stop = f64(2 * pi * 100)

    t = np.arange(SIM_PARAM.time.start, SIM_PARAM.time.stop, SIM_PARAM.time.step)

    X0 = np.array([0, 0, deg2rad(180), 0])

    X = integrate.odeint(dyn_commande, X0, t)

    print(X)
    print("type", X.dtype)
    print("shape", X.shape)

    plt.plot(t, X[:, 0], "r", t, long_sin(t), "b")
    plt.show()
    plt.plot(t, X[:, 1], "r", t, long_cos(t), "b")
    plt.show()
    plt.plot(COUPLE, "r")
    plt.plot(DIRECTION, "b")
    plt.show()
    plt.plot(X[:, 0], X[:, 1], "r", long_sin(t), long_cos(t), "b")
    plt.show()
    plt.plot(t, X[:, 2], "r", t, X[:, 3], "b")
    plt.show()


def dyn_base(X: NDArray[f64], t) -> NDArray[f64]:
    _, _, psi, v = X
    x_dot = v * np.cos(psi, dtype=f64)
    y_dot = v * np.sin(psi, dtype=f64)
    psi_dot = 0
    v_dot = 0
    return np.array([x_dot, y_dot, psi_dot, v_dot], dtype=f64)


def dyn_commande(X: NDArray[f64], t) -> NDArray[f64]:
    couple, braquage = commande_moteur_direction(X, t)
    x_dot, y_dot, psi_dot, v_dot = dyn_base(X, t)
    psi_dot += np.tan(braquage) * X[3] / SIM_PARAM.car.length
    v_dot += couple / SIM_PARAM.car.mass
    return np.array([x_dot, y_dot, psi_dot, v_dot])


def commande_moteur_direction(
    X: NDArray[f64],
    t: f64,
) -> tuple[f64, f64]:
    x, y, v, psi = X
    dt = SIM_PARAM.time.step
    XY = np.array([x, y], dtype=f64)
    V_XY = v * np.array([np.cos(psi), np.sin(psi)], dtype=f64)

    # trajectoire et ses dérivées
    x_r, y_r = SIM_PARAM.command.trajectory
    # (x, y) de référence aux instants t, t-1 et t-2
    XY_rm0 = np.array([x_r(t), y_r(t)], dtype=f64)
    XY_rm1 = np.array([x_r(t - dt), y_r(t - dt)], dtype=f64)
    XY_rm2 = np.array([x_r(t - 2 * dt), y_r(t - 2 * dt)], dtype=f64)
    # (dx/dt, dy/dt) de référence à t et t-1
    XYdot_rm0 = (XY_rm0 - XY_rm1) / dt
    XYdot_rm1 = (XY_rm1 - XY_rm2) / dt
    # (d²x/dt², d²y/dt²) de référence à t
    XYddot_r = (XYdot_rm0 - XYdot_rm1) / dt

    # paramètres du correcteur Proportionnelle Dérivée
    lam = np.array(SIM_PARAM.command.lam[:], dtype=f64)
    mu = np.array(SIM_PARAM.command.mu[:], dtype=f64)

    E = XY - XY_rm0
    E_dot = V_XY - XYdot_rm0
    A_XY = XYddot_r - mu * E_dot - lam * E
    rot = np.array(
        [[np.cos(-psi), np.sin(-psi)], [-np.sin(-psi), np.cos(-psi)]], dtype=f64
    )
    A_FL = rot @ A_XY

    a_fwd = A_FL[0]
    a_lat = A_FL[1]

    try:
        C_m = a_fwd * SIM_PARAM.car.mass
        delta = np.arctan(SIM_PARAM.car.length * a_lat / (v * v))
    except ZeroDivisionError:
        C_m = a_fwd * SIM_PARAM.car.mass
        delta = f64(0)

    # C_m = f64(0.1)
    # delta = f64(-0.1)

    delta = f64(max(-np.pi / 4, min(np.pi / 4, delta)))

    COUPLE.append(C_m)
    DIRECTION.append(delta)

    return (C_m, delta)


def derive(f: Callable[[f64], f64], dt: f64) -> Callable[[f64], f64]:
    def fdot(t: f64) -> f64:
        return (f(t) - f(t - dt)) / dt

    return fdot


def long_sin(t):
    return 10 * np.sin(t / 100)


def long_cos(t):
    return 10 - 10 * np.cos(t / 100)


if __name__ == "__main__":
    SIM_PARAM = SimulationParameters.from_default()
    COUPLE = []
    DIRECTION = []
    main()
