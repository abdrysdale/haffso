import numpy as np
from scipy import interpolate
import scipy.io


def input_parameters():

    mat = scipy.io.loadmat("Input_Variables")

    inletp = mat["Aortic_Pressure_L"].squeeze()
    inflow = mat["Flow_LCA"].squeeze()
    LV_pres = mat["LV_Pressure"].squeeze()
    LV_pres = LV_pres * 5 / 6
    time = mat["t"].squeeze()
    dt = mat["dt"].squeeze()

    return dt, time, inflow, inletp, LV_pres
