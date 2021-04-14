import numpy as np
from scipy import interpolate
import scipy.io


def User_Variables():
    dx = 0.01
    # desired maximum dx (in centimetres)
    dt = 1e-3
    # time step (in seconds)
    rho = 1.06
    # blood, density
    mu = 0.04
    # blood, dynamic viscosity
    xi = 22
    # friction coefficient
    max_cycle = 3
    # max number of cardiac cycles
    ncycle = max_cycle
    tol = 0.5
    # convergence tolerance

    return dx, dt, rho, mu, xi, max_cycle, ncycle, tol


def input_parameters():

    mat = scipy.io.loadmat("Input_Variables")

    inletp = mat["Aortic_Pressure_L"].squeeze()
    inflow = mat["Flow_LCA"].squeeze()
    LV_pres = mat["LV_Pressure"].squeeze()
    LV_pres = LV_pres * 5 / 6
    time = mat["t"].squeeze()
    dt = mat["dt"].squeeze()

    return dt, time, inflow, inletp, LV_pres
